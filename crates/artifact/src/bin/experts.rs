//! ignis-artifact-experts: Qwen4-35B-A3B's routed experts in NVFP4, from the
//! published checkpoint (GitHub #845, `docs/formats/flash-next-layout.md`
//! §15; the mechanics are `ignis_artifact::flash_next::nvfp4`).
//!
//! Usage:
//!   ignis-artifact-experts convert --checkpoint <dir> --base <model.ignis> --work <dir> [--threads N]
//!   ignis-artifact-experts pack --base <model.ignis> --work <dir> --weights-id <id> --date <YYYY-MM-DD>
//!                               [--smallest-card <GB>] [--added-part <part>]... --out <model.ignis>
//!   ignis-artifact-experts check --base <model.ignis> --work <dir> --file <model.ignis>
//!   ignis-artifact-experts reencode --nvfp4 <model.ignis> --checkpoint <dir> [--source <ignis-source.json>]
//!                                   --layers <list> [--scales maxima|published] --work <dir> [--threads N] [--oracle]
//!
//! `convert` reads the routed experts of the checkpoint in `<dir>` (its shards,
//! their index and the source record its download left,
//! `tools/qwen4-nvfp4-experts/fetch.py`), at the sizes of the trellis model
//! `--base`, and writes them as NVFP4 records into the work tree, each layer
//! checked by the oracle before it is marked done; a layer done already is
//! kept. At most 4 threads (`--threads`, default 2). `pack` writes the trellis
//! model again as one `.ignis` file, its routed experts the work tree's
//! records and everything else as it is, then runs `check`, which reads both
//! files whole: every object of the trellis file that is not a routed expert
//! is in the new one with the same bytes, every routed expert is the work
//! tree's record, and nothing else is there. `--added-part dflash2` carries
//! the part added beside the trellis file in a file of its own
//! (`<model>.dflash2.ignis`, the DFlash2 drafter) into the new file as a part
//! of its own, with its record, both as they are; `check` holds every part
//! after the trellis file's to the one beside it.
//!
//! `reencode` (GitHub #963) writes a work tree for an abliteration of the
//! model: every record and activation scalar of the NVFP4 file `--nvfp4` as it
//! is, but the down projections of the layers `--layers` names (`3-31`, or
//! `0,3-5`), which it encodes from the BF16 checkpoint in `--checkpoint` by
//! Model Optimizer's weight rule (`flash_next::nvfp4::quantize`): on scales of
//! the weights' maxima (`--scales maxima`, the default), or, record by record,
//! on the published record's own weight scale, divisor and block scales with
//! only the codes rounded again, where that gives no larger squared weight
//! error than the maxima (`--scales published`). `--source`
//! is the checkpoint's source record (repository, revision, each shard's
//! bytes and SHA-256), by default its `ignis-source.json`. `--oracle` holds
//! every other record whose BF16 weights are on disk to them, and counts what
//! matches. At most 4 threads (`--threads`, default 2). `pack` takes the tree
//! with the abliteration's trellis file as `--base`.
//!
//! Exit status: 0 when done, 1 on an error, 2 on a wrong command line.

use std::path::PathBuf;

use ignis_artifact::flash_next::nvfp4::convert::{convert, Convert};
use ignis_artifact::flash_next::nvfp4::pack::{check, pack, Checked, Pack};
use ignis_artifact::flash_next::nvfp4::reencode::{parse_layers, reencode, Reencode, Scales};
use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::{ArtifactError, Reader};

const USAGE: &str = "usage: ignis-artifact-experts convert --checkpoint <dir> --base <model.ignis> --work <dir> [--threads N]\n\
                     \x20      ignis-artifact-experts pack --base <model.ignis> --work <dir> --weights-id <id> --date <YYYY-MM-DD> \
                     [--smallest-card <GB>] [--added-part <part>]... --out <model.ignis>\n\
                     \x20      ignis-artifact-experts check --base <model.ignis> --work <dir> --file <model.ignis>\n\
                     \x20      ignis-artifact-experts reencode --nvfp4 <model.ignis> --checkpoint <dir> [--source <ignis-source.json>] \
                     --layers <list> [--scales maxima|published] --work <dir> [--threads N] [--oracle]";

fn main() {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| usage_error("a command is missing"));
    let known: &[&str] = match command.as_str() {
        "convert" => &["--checkpoint", "--base", "--work", "--threads"],
        "pack" => &["--base", "--work", "--weights-id", "--date", "--smallest-card", "--added-part", "--out"],
        "check" => &["--base", "--work", "--file"],
        "reencode" => &["--nvfp4", "--checkpoint", "--source", "--layers", "--scales", "--work", "--threads", "--oracle"],
        other => usage_error(&format!("unknown command: {other}")),
    };
    let (mut flags, mut added_parts, mut oracle) = (std::collections::HashMap::new(), Vec::new(), false);
    while let Some(flag) = args.next() {
        if !known.contains(&flag.as_str()) {
            usage_error(&format!("unknown argument of {command}: {flag}"));
        }
        if flag == "--oracle" {
            oracle = true;
            continue;
        }
        let value = args.next().unwrap_or_else(|| usage_error(&format!("{flag} takes a value")));
        match flag.as_str() {
            "--added-part" => added_parts.push(value),
            _ => drop(flags.insert(flag, value)),
        }
    }
    let mut take = |flag: &str| flags.remove(flag);
    let path = |value: Option<String>, flag: &str| PathBuf::from(value.unwrap_or_else(|| usage_error(&format!("{flag} is required"))));
    let done = match command.as_str() {
        "convert" => {
            let options = Convert {
                checkpoint: path(take("--checkpoint"), "--checkpoint"),
                work: path(take("--work"), "--work"),
                threads: take("--threads").map_or(2, |n| positive(Some(n), "--threads") as usize),
            };
            let base = path(take("--base"), "--base");
            Reader::open(&base).and_then(|reader| FlashNextGeometry::of(&reader)).and_then(|geometry| {
                let oracle = convert(&options, &geometry, &|line| eprintln!("{line}"))?;
                println!("converted: {oracle:?}");
                Ok(())
            })
        }
        "pack" => {
            let options = Pack {
                base: path(take("--base"), "--base"),
                work: path(take("--work"), "--work"),
                weights_id: take("--weights-id").unwrap_or_else(|| usage_error("--weights-id is required")),
                date: take("--date").unwrap_or_else(|| usage_error("--date is required: the day these weights are from")),
                smallest_card_gb: take("--smallest-card").map(|n| positive(Some(n), "--smallest-card")),
                added_parts,
            };
            let out = path(take("--out"), "--out");
            pack(&options, &out, &mut |line| eprintln!("{line}"))
                .and_then(|file| check(&options.base, &file, &options.work, &mut |line| eprintln!("{line}")).map(|checked| (file, checked)))
                .map(|(file, checked)| {
                    report(&checked);
                    println!("finished {}", file.display());
                })
        }
        "check" => {
            let (base, work, file) = (path(take("--base"), "--base"), path(take("--work"), "--work"), path(take("--file"), "--file"));
            check(&base, &file, &work, &mut |line| eprintln!("{line}")).map(|checked| report(&checked))
        }
        "reencode" => {
            let layers = take("--layers").unwrap_or_else(|| usage_error("--layers is required: the layers whose down projections changed"));
            let options = Reencode {
                nvfp4: path(take("--nvfp4"), "--nvfp4"),
                checkpoint: path(take("--checkpoint"), "--checkpoint"),
                source: take("--source").map(PathBuf::from),
                layers: parse_layers(&layers).unwrap_or_else(|| usage_error(&format!("--layers takes numbers and ranges, as 3-31 or 0,3-5: {layers}"))),
                work: path(take("--work"), "--work"),
                threads: take("--threads").map_or(2, |n| positive(Some(n), "--threads") as usize),
                oracle,
                scales: take("--scales").map_or(Scales::Maxima, |name| {
                    Scales::named(&name).unwrap_or_else(|| usage_error(&format!("--scales takes maxima or published: {name}")))
                }),
            };
            reencode(&options, &|line| eprintln!("{line}")).map(|done| {
                println!(
                    "re-encoded {} records ({} on the published scales, {} by the maxima), kept {} as the NVFP4 file's",
                    done.encoded, done.ways.on_published_scales, done.ways.on_maxima, done.kept
                );
                if let Some(oracle) = done.oracle {
                    println!("oracle: {oracle:?}");
                }
            })
        }
        _ => unreachable!("the command was checked above"),
    };
    if let Err(error) = done {
        let error: ArtifactError = error;
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn report(checked: &Checked) {
    println!(
        "kept {} objects ({} bytes) of the trellis file as they are, sha256 over their names and hashes {}; \
         {} objects of the parts added beside it and their records, carried as they are; {} NVFP4 records; {} activation divisors and scales; parts {}",
        checked.kept,
        checked.kept_bytes,
        checked.kept_sha256,
        checked.added,
        checked.records,
        checked.scalars,
        checked.parts.join(", ")
    );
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
