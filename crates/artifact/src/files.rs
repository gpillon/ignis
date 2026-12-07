//! An artifact's files behind one run of offsets (GitHub #809).
//!
//! A `.ninfer` is one file, and an object's absolute offset is its offset in
//! it. A `.ignis` model may be several: each file then has its own range of
//! absolute offsets, 4096-aligned and after the one before, so an offset says
//! which file it is in and a single file's offsets are its own. Nothing spans
//! two files: no object does, and between the last object of a file and the
//! first of the next there is always the next file's header.
//!
//! [`Reader`](crate::Reader) reads through [`MappedFiles`]; a loader that
//! reads the weights itself, by offset and on threads of its own, opens
//! [`ArtifactFile`] or [`ArtifactReader`] on the artifact's path.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::{align_up, direct_io, fail, ignis, DirectReader, Result, DIRECT_IO_ALIGNMENT};

/// One file of an artifact, and where its offsets start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Place {
    pub path: PathBuf,
    pub base: u64,
    pub bytes: u64,
}

impl Place {
    /// `files`, each after the one before.
    pub fn in_order(files: impl IntoIterator<Item = (PathBuf, u64)>) -> Result<Vec<Self>> {
        let mut places = Vec::new();
        let mut base = 0;
        for (path, bytes) in files {
            places.push(Self { path, base, bytes });
            base = align_up(base + bytes, DIRECT_IO_ALIGNMENT, "artifact file offsets")?;
        }
        Ok(places)
    }

    /// Those of `places` that are there, each with the offsets it has among
    /// them all. The first is kept in any case: opening it refuses a missing one.
    pub fn present(mut places: Vec<Self>) -> Vec<Self> {
        places.retain(|place| place.base == 0 || place.path.exists());
        places
    }

    /// The files of the artifact at `path`, whichever of them it is.
    fn of(path: &Path) -> Result<Vec<Self>> {
        if ignis::is_ignis(path) {
            return ignis::places(path).map(Self::present);
        }
        let bytes = std::fs::metadata(path).map_err(|e| fail(format!("stat {}: {e}", path.display())))?.len();
        Self::in_order([(path.to_path_buf(), bytes)])
    }
}

/// The file of `bases` that `offset` is in, and where in it: past the end of
/// the one before, for an offset of a file that is not there.
fn locate(bases: impl DoubleEndedIterator<Item = u64> + ExactSizeIterator, offset: u64) -> (usize, u64) {
    let (at, base) = bases.enumerate().rev().find(|&(_, base)| base <= offset).unwrap_or((0, 0));
    (at, offset - base)
}

/// An artifact's files mapped, each with the handle its direct reads use.
pub(crate) struct MappedFiles(Vec<MappedFile>);

struct MappedFile {
    place: Place,
    /// Kept alive so the mapping's backing handle stays valid.
    _file: File,
    map: Mmap,
    direct: direct_io::DirectFile,
}

impl MappedFiles {
    pub fn open(places: Vec<Place>) -> Result<Self> {
        let open = |place: Place| {
            let path = &place.path;
            let file = File::open(path).map_err(|e| fail(format!("open {}: {e}", path.display())))?;
            let map = unsafe { Mmap::map(&file) }.map_err(|e| fail(format!("mmap {}: {e}", path.display())))?;
            let direct = direct_io::DirectFile::open(path)
                .map_err(|e| fail(format!("open direct handle for {}: {e}", path.display())))?;
            Ok(MappedFile { place, _file: file, map, direct })
        };
        Ok(Self(places.into_iter().map(open).collect::<Result<_>>()?))
    }

    /// The first file's bytes: the whole artifact, where it is one file.
    pub fn first(&self) -> &[u8] {
        &self.0[0].map
    }

    /// The first file's name.
    pub fn first_name(&self) -> String {
        let path = &self.0[0].place.path;
        path.file_name().unwrap_or(path.as_os_str()).to_string_lossy().into_owned()
    }

    /// The size of every file that is there, together.
    pub fn bytes(&self) -> u64 {
        self.0.iter().map(|file| file.place.bytes).sum()
    }

    fn at(&self, offset: u64) -> (&MappedFile, u64) {
        let (file, within) = locate(self.0.iter().map(|file| file.place.base), offset);
        (&self.0[file], within)
    }

    /// The `bytes` bytes at `offset`, all in one file.
    pub fn slice(&self, offset: u64, bytes: u64) -> Result<&[u8]> {
        let (file, start) = self.at(offset);
        start
            .checked_add(bytes)
            .and_then(|end| file.map.get(start as usize..end as usize))
            .ok_or_else(|| fail("object payload extends beyond the file"))
    }

    pub fn read_direct(&self, offset: u64, destination: &mut [u8]) -> std::io::Result<usize> {
        let (file, within) = self.at(offset);
        file.direct.read(within, destination)
    }
}

/// An artifact's bytes to read and seek in, by absolute offset.
pub struct ArtifactFile {
    files: Vec<(Place, File)>,
    current: usize,
}

impl ArtifactFile {
    /// Open the artifact at `path`.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let places = Place::of(path).map_err(std::io::Error::other)?;
        let files = places.into_iter().map(|place| File::open(&place.path).map(|file| (place, file)));
        Ok(Self { files: files.collect::<std::io::Result<_>>()?, current: 0 })
    }
}

impl Read for ArtifactFile {
    /// Reads on to the end of the file it is in, never into the next.
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        self.files[self.current].1.read(buffer)
    }
}

impl Seek for ArtifactFile {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        let here = self.files[self.current].0.base + self.files[self.current].1.stream_position()?;
        let offset = match to {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::Current(by) => here.checked_add_signed(by),
            SeekFrom::End(by) => self.files.last().and_then(|(place, _)| (place.base + place.bytes).checked_add_signed(by)),
        }
        .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        let (current, within) = locate(self.files.iter().map(|(place, _)| place.base), offset);
        self.current = current;
        self.files[current].1.seek(SeekFrom::Start(within))?;
        Ok(offset)
    }
}

/// An artifact's bytes read unbuffered, by absolute offset ([`DirectReader`]).
pub struct ArtifactReader(Vec<(Place, DirectReader)>);

impl ArtifactReader {
    /// Open the artifact at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        let files = Place::of(path)?.into_iter().map(|place| DirectReader::open(&place.path).map(|file| (place, file)));
        Ok(Self(files.collect::<Result<_>>()?))
    }

    pub fn is_unbuffered(&self) -> bool {
        self.0.iter().all(|(_, file)| file.is_unbuffered())
    }

    pub fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<usize> {
        let (file, within) = locate(self.0.iter().map(|(place, _)| place.base), offset);
        self.0[file].1.read_at(within, buffer)
    }
}
