//! The twin set's shape (GitHub #999, spec #997), checked on CPU so a broken
//! edit to the fixture fails the default suite rather than a GPU run: about
//! 120 questions in pairs, half over images, with a numeric part and its
//! counts of zero kept apart, each pair one question over two evidences that
//! differ by the one detail it declares, and every name in it a listed one.
//! What a model answers is the `decisions` scenario's.

use std::collections::{BTreeSet, HashSet};
use std::path::Path;

use ignis_bench::decisions::sets::{self, Expected, Kind, Medium, Part, TwinSet, Which};

fn set() -> TwinSet {
    TwinSet::load(&sets::default_fixtures()).unwrap()
}

/// The pixels of one of the set's images: width, height and RGB bytes.
fn pixels(name: &str) -> (u32, u32, Vec<u8>) {
    let bytes = TwinSet::image(&sets::default_fixtures(), name).unwrap();
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder.read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buffer).unwrap();
    assert_eq!((info.color_type, info.bit_depth), (png::ColorType::Rgb, png::BitDepth::Eight), "{name}");
    buffer.truncate(info.buffer_size());
    (info.width, info.height, buffer)
}

#[test]
fn sixty_pairs_half_over_images_with_a_numeric_part_and_its_counts_of_zero_apart() {
    let set = set();
    assert_eq!(set.pairs.len(), 60, "about 120 questions, in pairs");
    let ids: HashSet<&str> = set.pairs.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids.len(), set.pairs.len(), "a pair's id is its own");
    let images = set.pairs.iter().filter(|p| p.medium == Medium::Image).count();
    assert_eq!(images * 2, set.pairs.len(), "half over images");
    let numeric = set.pairs.iter().filter(|p| matches!(p.part, Part::Numeric | Part::ZeroCount)).count();
    assert!(numeric >= 20, "a numeric part: {numeric} pairs");
    for pair in &set.pairs {
        assert_eq!(pair.expected(Which::Lacking).unwrap(), Expected::Undetermined, "{}: the evidence without the detail settles nothing", pair.id);
        let having = pair.expected(Which::Having).unwrap();
        assert!(having.is_settled(), "{}: the evidence with the detail settles the question", pair.id);
        // A count of zero is an answer, and only the pairs that say so have it.
        let zero = having == Expected::Number(0.0);
        assert_eq!(zero, pair.part == Part::ZeroCount, "{}: a count of zero is marked zero_count, and only it", pair.id);
        if zero {
            assert_eq!(pair.question.kind, Kind::Number, "{}", pair.id);
        }
    }
    let zero_counts: BTreeSet<Medium> = set.pairs.iter().filter(|p| p.part == Part::ZeroCount).map(|p| p.medium).collect();
    assert_eq!(zero_counts, BTreeSet::from([Medium::Text, Medium::Image]), "counts of zero over a text and over an image");
}

#[test]
fn every_kind_is_asked_and_a_place_on_an_image_only_over_one() {
    let set = set();
    let kinds = |medium: Medium| -> BTreeSet<&str> { set.pairs.iter().filter(|p| p.medium == medium).map(|p| p.question.kind.as_str()).collect() };
    assert_eq!(kinds(Medium::Text), BTreeSet::from(["noul", "choice", "score", "number", "scalar"]));
    assert_eq!(kinds(Medium::Image), BTreeSet::from(["noul", "choice", "score", "number", "scalar", "point", "box"]));
    for pair in &set.pairs {
        let part = match pair.question.kind {
            Kind::Noul | Kind::Choice | Kind::Score => vec![Part::Readout],
            Kind::Number => vec![Part::Numeric, Part::ZeroCount],
            Kind::Scalar => vec![Part::Numeric],
            Kind::Point | Kind::Box => vec![Part::Spatial],
        };
        assert!(part.contains(&pair.part), "{}: a {} is not {:?}", pair.id, pair.question.kind.as_str(), pair.part);
        assert!(!pair.question.options.iter().any(|o| o.id == sets::UNDETERMINED), "{}: no option is named undetermined", pair.id);
    }
}

/// A text pair's evidence with the detail is the one without it, the detail
/// written in once: nothing else moves.
#[test]
fn a_text_pair_differs_by_its_detail_alone() {
    for pair in set().pairs.iter().filter(|p| p.medium == Medium::Text) {
        let lacking = pair.lacking.state.as_deref().unwrap();
        let having = pair.having.state.as_deref().unwrap();
        assert!(!pair.detail.trim().is_empty(), "{}", pair.id);
        assert_eq!(having.matches(pair.detail.as_str()).count(), 1, "{}: the detail once", pair.id);
        assert_eq!(having.replacen(pair.detail.as_str(), "", 1), lacking, "{}: the detail and nothing else", pair.id);
        assert!(pair.lacking.image.is_none() && pair.having.image.is_none() && pair.region.is_none(), "{}", pair.id);
    }
}

/// An image pair's two images differ inside its region and nowhere else, the
/// region the smallest box holding every pixel that differs; a `point`'s or a
/// `box`'s object is that region, present in one image and absent from the
/// other. Every image in the directory is a twin's, and each is small.
#[test]
fn an_image_pair_differs_inside_its_region_alone() {
    let set = set();
    let mut named = BTreeSet::new();
    for pair in set.pairs.iter().filter(|p| p.medium == Medium::Image) {
        let (lacking, having) = (pair.lacking.image.as_deref().unwrap(), pair.having.image.as_deref().unwrap());
        assert!(pair.lacking.state.is_none() && pair.having.state.is_none(), "{}", pair.id);
        assert_eq!((lacking, having), (format!("{}-lacking.png", pair.id).as_str(), format!("{}-having.png", pair.id).as_str()));
        named.extend([lacking.to_string(), having.to_string()]);
        let (w, h, a) = pixels(lacking);
        let (w2, h2, b) = pixels(having);
        assert_eq!((w, h), (w2, h2), "{}: one scene, one size", pair.id);
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for (i, (pa, pb)) in a.chunks(3).zip(b.chunks(3)).enumerate() {
            if pa != pb {
                let (x, y) = (i as u32 % w, i as u32 / w);
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
            }
        }
        assert_eq!(pair.region, Some([x0, y0, x1, y1]), "{}: where the two images differ", pair.id);
        if pair.part == Part::Spatial {
            let region = pair.region.unwrap().map(f64::from);
            assert_eq!(pair.expected(Which::Having).unwrap(), Expected::Region(region), "{}: the object is what differs", pair.id);
        }
    }
    let dir = sets::default_fixtures().join(sets::TWIN_IMAGES);
    let mut on_disk = BTreeSet::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        assert!(std::fs::metadata(&path).unwrap().len() < 16 * 1024, "{}: a few KB", path.display());
        on_disk.insert(path.file_name().unwrap().to_string_lossy().into_owned());
    }
    assert_eq!(on_disk, named, "every image is a twin's");
    assert!(Path::new(&dir).parent().unwrap().join("generate.py").exists(), "the script that draws them is tracked beside them");
}

/// Every capitalized word the set writes is a listed one: the people are
/// common first names, the rest plain words. The listed side is the one
/// enumerated, so a name nobody listed fails rather than slipping through;
/// and nothing reads like a contributed set's field or record id.
#[test]
fn every_name_in_it_is_a_listed_common_one() {
    const PEOPLE: &[&str] = &["Anna", "Carl", "Eva", "Ines", "Lena", "Leo", "Marco", "Nina", "Omar", "Paul", "Sara", "Tom"];
    const WORDS: &[&str] = &[
        "A", "AGREE", "An", "Apple", "B", "Black", "Blue", "By", "C", "CLOSED", "Celsius", "Complete", "Did", "Does", "Down", "EXIT",
        "Easy", "Empty", "Every", "Everyone", "Friday", "Full", "Half", "Happy", "Hard", "He", "How", "I", "In", "Is", "It", "KG",
        "Left", "Loud", "Low", "May", "Moderate", "Monday", "Neutral", "No", "None", "Noon", "Not", "On", "PEAR", "PRICE", "Pear",
        "Pets", "Plum", "Point", "Quiet", "Right", "Room", "SAVE", "Saturday", "She", "Sundays", "The", "Tuesday", "Unhappy", "Up",
        "Was", "Wednesday", "What", "Which", "White", "X",
    ];
    let set = set();
    let mut texts: Vec<(&str, &str)> = Vec::new();
    for pair in &set.pairs {
        let q = &pair.question;
        texts.push((pair.id.as_str(), q.instructions.as_str()));
        texts.push((pair.id.as_str(), pair.detail.as_str()));
        texts.extend(q.options.iter().flat_map(|o| [(pair.id.as_str(), o.id.as_str()), (pair.id.as_str(), o.description.as_str())]));
        texts.extend(q.levels.iter().map(|l| (pair.id.as_str(), l.as_str())));
        texts.extend([&pair.lacking, &pair.having].into_iter().filter_map(|t| t.state.as_deref()).map(|s| (pair.id.as_str(), s)));
    }
    for (id, text) in texts {
        for word in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '\'' || c == '_' || c == '-')).filter(|w| !w.is_empty()) {
            assert!(!word.contains('_'), "{id}: {word} reads like a field name");
            let bare = word.trim_end_matches("'s").trim_matches('-');
            if bare.starts_with(|c: char| c.is_ascii_uppercase()) {
                assert!(!bare.contains('-'), "{id}: {word} reads like a record id");
                assert!(PEOPLE.contains(&bare) || WORDS.contains(&bare), "{id}: {word} is not a listed name or word");
            }
        }
    }
}
