//! ignis-artifact-file: the files of a `.ignis` model (GitHub #809,
//! `docs/formats/ignis-file.md`; the mechanics are `ignis_artifact::ignis::pack`).
//!
//! Usage:
//!   ignis-artifact-file repack --main <main.ninfer> [--part <name>=<companion.ninfer>]...
//!                              [--parts-of <model.ignis>] --smallest-card <GB> --date <YYYY-MM-DD>
//!                              [--version N] --out <model.ignis> [--parts | --piece-mib N]
//!   ignis-artifact-file join <file.ignis> --out <model.ignis>
//!   ignis-artifact-file split <file.ignis> --out <model.ignis> --parts | --piece-mib N
//!   ignis-artifact-file add <file.ignis> --part <name>=<companion.ninfer> --main <main.ninfer>
//!                           --date <YYYY-MM-DD> [--version N]
//!   ignis-artifact-file replace <file.ignis> --part <name>=<companion.ninfer> --main <main.ninfer>
//!                               --date <YYYY-MM-DD> [--version N] --out <model.ignis> [--parts | --piece-mib N]
//!   ignis-artifact-file check <file.ignis>
//!   ignis-artifact-file set <file.ignis> <key> <JSON value | --remove>
//!   ignis-artifact-file compare <a.ignis> <b.ignis>
//!
//! `repack` turns a `.ninfer` model into a `.ignis`, its companions (the MTP
//! head `mtp`, the vision encoder `vision`) parts of it, every object byte for
//! byte as it is: no weight is converted again. `--parts-of` carries into it
//! the parts loaded on their own of a `.ignis` model of the same family and
//! other weights, each as it is with what its conversion recorded: an
//! abliteration's file holds the published model's MTP head, vision tower and
//! drafter (GitHub #962), whatever the abliterated checkpoint stores for
//! them: nothing checks those parts against it. `join` writes a model's files
//! as one and `split` as several: `--parts` puts each part in a file of its
//! own, `--piece-mib` cuts pieces of at most that size. ignis loads a model
//! from any of these, so neither is ever needed to load one. `add` writes a
//! part loaded on its own that the model's file lacks, such as Qwen4-35B-A3B's
//! DFlash2 drafter, in a file of its own beside it, `<model>.<part>.ignis`,
//! which a load finds when the part is asked for: the model's file is left as
//! it is, so whoever has it downloads the new file alone. The companion is
//! held to the `.ninfer` main container it is pinned to, and that container to
//! the model, which reads every byte of it. `replace` writes a model again
//! with a part loaded on its own from a later conversion of it, such as the
//! MTP head Qwen updated after Qwen4-35B-A3B's trunk (GitHub #972): every
//! other part as it is, byte for byte, so the model keeps its name; the
//! companion is held to the main container it is pinned to, of the model's
//! family, and its part's version is the next one unless `--version` says.
//! `check` reads every byte against
//! the hashes the index holds, of a model or of an added file; a start reads
//! the index and the files' sizes alone. `set` changes the metadata in place,
//! as the memory of the smallest card the model is for:
//! `set model.ignis smallest_card_gb 16`. `compare` reads every byte of two
//! models and says, object by object, which are the same bytes under the same
//! description in the same part, which differ and how, and which one side
//! alone holds, grouped by name with its numbers as `N` (GitHub #963:
//! `layers.N.mlp.experts.N.down_proj`, with its count and its layers); it
//! exits 0 when it ran, whatever it found.
//!
//! `<file.ignis>` is any file of the model. Exit status: 0 when done, 1 on an
//! error or damaged bytes, 2 on a wrong command line.

use std::path::{Path, PathBuf};

use ignis_artifact::ignis::compare::compare;
use ignis_artifact::ignis::pack::{add, repack, repack_carrying, replace, rewrite, set_metadata, verify, Add, Layout, Repack, Replace};
use ignis_artifact::ArtifactError;

const USAGE: &str = "usage: ignis-artifact-file repack --main <main.ninfer> [--part <name>=<companion.ninfer>]... \
                     [--parts-of <model.ignis>] --smallest-card <GB> --date <YYYY-MM-DD> [--version N] --out <model.ignis> \
                     [--parts | --piece-mib N]\n\
                     \x20      ignis-artifact-file join <file.ignis> --out <model.ignis>\n\
                     \x20      ignis-artifact-file split <file.ignis> --out <model.ignis> --parts | --piece-mib N\n\
                     \x20      ignis-artifact-file add <file.ignis> --part <name>=<companion.ninfer> --main <main.ninfer> \
                     --date <YYYY-MM-DD> [--version N]\n\
                     \x20      ignis-artifact-file replace <file.ignis> --part <name>=<companion.ninfer> --main <main.ninfer> \
                     --date <YYYY-MM-DD> [--version N] --out <model.ignis> [--parts | --piece-mib N]\n\
                     \x20      ignis-artifact-file check <file.ignis>\n\
                     \x20      ignis-artifact-file set <file.ignis> <key> <JSON value | --remove>\n\
                     \x20      ignis-artifact-file compare <a.ignis> <b.ignis>";

fn main() {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| usage_error("a command is missing"));
    let done = match command.as_str() {
        "repack" => repack_files(args),
        "add" => add_part(args),
        "replace" => replace_part(args),
        "join" | "split" => {
            let file = given(args.next(), "<file.ignis>");
            let options = Output::read(&mut args, &mut |flag, _| usage_error(&format!("unknown argument: {flag}")));
            match (command.as_str(), options.layout) {
                ("split", Layout::One) => usage_error("split takes --parts or --piece-mib"),
                ("join", Layout::Parts | Layout::Pieces { .. }) => usage_error("join writes one file"),
                _ => written(rewrite(Path::new(&file), &options.out, options.layout, &mut |line| eprintln!("{line}"))),
            }
        }
        "check" => {
            let file = given(args.next(), "<file.ignis>");
            verify(Path::new(&file), &mut |line| println!("{line}")).and_then(|damaged| match damaged[..] {
                [] => Ok(()),
                _ => Err(ArtifactError::new(format!("damaged parts: {}", damaged.join(", ")))),
            })
        }
        "set" => {
            let file = given(args.next(), "<file.ignis>");
            let key = given(args.next(), "<key>");
            let value = given(args.next(), "a JSON value or --remove");
            let value = match value.as_str() {
                "--remove" => None,
                // what is no JSON is a word, so that a name needs no quotes
                word => Some(serde_json::from_str(word).unwrap_or_else(|_| word.into())),
            };
            set_metadata(Path::new(&file), &key, value)
        }
        "compare" => {
            let a = given(args.next(), "<a.ignis>");
            let b = given(args.next(), "<b.ignis>");
            if let Some(more) = args.next() {
                usage_error(&format!("unknown argument: {more}"));
            }
            compare(Path::new(&a), Path::new(&b), &mut |line| eprintln!("{line}")).map(|found| print!("{found}"))
        }
        other => usage_error(&format!("unknown command: {other}")),
    };
    if let Err(error) = done {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

/// Where a command writes a model, and in which files.
struct Output {
    out: PathBuf,
    layout: Layout,
}

impl Output {
    /// Read the rest of `args`; a flag that is not the output's goes to
    /// `other`, with the arguments after it.
    fn read(args: &mut impl Iterator<Item = String>, other: &mut dyn FnMut(&str, &mut dyn Iterator<Item = String>)) -> Self {
        let (mut out, mut layout) = (None, Layout::One);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--out" => out = Some(PathBuf::from(given(args.next(), "--out's file"))),
                "--parts" => layout = Layout::Parts,
                "--piece-mib" => layout = Layout::Pieces { bytes: positive(args.next(), "--piece-mib") << 20 },
                flag => other(flag, args),
            }
        }
        Self { out: out.unwrap_or_else(|| usage_error("--out is required")), layout }
    }
}

fn repack_files(mut args: impl Iterator<Item = String>) -> Result<(), ArtifactError> {
    let (mut main, mut companions, mut smallest_card_gb, mut date, mut version) = (None, Vec::new(), None, None, 1);
    let mut parts_of = None;
    let output = Output::read(&mut args, &mut |flag, args| match flag {
        "--main" => main = args.next().map(PathBuf::from),
        "--parts-of" => parts_of = Some(PathBuf::from(given(args.next(), "--parts-of's <model.ignis>"))),
        "--part" => match args.next().as_deref().and_then(|part| part.split_once('=')) {
            Some((name, path)) => companions.push((name.to_owned(), PathBuf::from(path))),
            None => usage_error("--part takes <name>=<companion.ninfer>"),
        },
        "--smallest-card" => smallest_card_gb = Some(positive(args.next(), "--smallest-card")),
        "--date" => date = args.next(),
        "--version" => version = positive(args.next(), "--version"),
        other => usage_error(&format!("unknown argument: {other}")),
    });
    let options = Repack {
        main: main.unwrap_or_else(|| usage_error("--main is required")),
        companions,
        smallest_card_gb: smallest_card_gb.unwrap_or_else(|| usage_error("--smallest-card is required")),
        version,
        date: date.unwrap_or_else(|| usage_error("--date is required: the day these weights are from")),
    };
    let progress = &mut |line: &str| eprintln!("{line}");
    written(match parts_of {
        Some(carried) => repack_carrying(&options, &carried, &output.out, output.layout, progress),
        None => repack(&options, &output.out, output.layout, progress),
    })
}

fn add_part(mut args: impl Iterator<Item = String>) -> Result<(), ArtifactError> {
    let model = PathBuf::from(given(args.next(), "<file.ignis>"));
    let (mut part, mut main, mut date, mut version) = (None, None, None, 1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--part" => match args.next().as_deref().and_then(|part| part.split_once('=')) {
                Some((name, path)) => part = Some((name.to_owned(), PathBuf::from(path))),
                None => usage_error("--part takes <name>=<companion.ninfer>"),
            },
            "--main" => main = args.next().map(PathBuf::from),
            "--date" => date = args.next(),
            "--version" => version = positive(args.next(), "--version"),
            other => usage_error(&format!("unknown argument: {other}")),
        }
    }
    let (part, companion) = part.unwrap_or_else(|| usage_error("--part is required"));
    let options = Add {
        model,
        main: main.unwrap_or_else(|| usage_error("--main is required: the .ninfer the companion is pinned to")),
        part,
        companion,
        version,
        date: date.unwrap_or_else(|| usage_error("--date is required: the day the part is from")),
    };
    written(add(&options, &mut |line| eprintln!("{line}")))
}

fn replace_part(mut args: impl Iterator<Item = String>) -> Result<(), ArtifactError> {
    let model = PathBuf::from(given(args.next(), "<file.ignis>"));
    let (mut part, mut main, mut date, mut version) = (None, None, None, None);
    let output = Output::read(&mut args, &mut |flag, args| match flag {
        "--part" => match args.next().as_deref().and_then(|part| part.split_once('=')) {
            Some((name, path)) => part = Some((name.to_owned(), PathBuf::from(path))),
            None => usage_error("--part takes <name>=<companion.ninfer>"),
        },
        "--main" => main = args.next().map(PathBuf::from),
        "--date" => date = args.next(),
        "--version" => version = Some(positive(args.next(), "--version")),
        other => usage_error(&format!("unknown argument: {other}")),
    });
    let (part, companion) = part.unwrap_or_else(|| usage_error("--part is required"));
    let options = Replace {
        model,
        main: main.unwrap_or_else(|| usage_error("--main is required: the .ninfer the companion is pinned to")),
        part,
        companion,
        version,
        date: date.unwrap_or_else(|| usage_error("--date is required: the day the part is from")),
    };
    written(replace(&options, &output.out, output.layout, &mut |line| eprintln!("{line}")))
}

fn written(file: Result<PathBuf, ArtifactError>) -> Result<(), ArtifactError> {
    file.map(|file| println!("finished {}", file.display()))
}

fn given(value: Option<String>, what: &str) -> String {
    value.unwrap_or_else(|| usage_error(&format!("{what} is missing")))
}

fn positive(value: Option<String>, flag: &str) -> u64 {
    match value.and_then(|v| v.parse::<u64>().ok()) {
        Some(n) if n > 0 => n,
        _ => usage_error(&format!("{flag} takes a positive integer")),
    }
}

fn usage_error(message: &str) -> ! {
    eprintln!("{message}\n{USAGE}");
    std::process::exit(2);
}
