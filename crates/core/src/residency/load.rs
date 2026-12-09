//! Filling the pinned host expert pool at load (spec flash-next/03,
//! acceptance 1): every expert projection, read from the artifact into the
//! pool at the offset the Flash-Next binder's expert index lays out, with
//! plain buffered reads (so a later load finds the file in the page cache).
//! The pool itself is the leaf residency's (`ignis_residency_host_pool`);
//! this module only reads into a byte slice, so it is pinned on the CPU.
//!
//! One handle reading the whole pool sequentially holds this drive to
//! ~1.3 GiB/s; splitting the layers across a few handles reading in
//! parallel reaches its ~2.8 GiB/s ceiling (measured on the real artifact,
//! `docs/findings/2026-10-09-flash-next-expert-pool-parallel-read.md`).
//! [`fill_expert_pool`] opens [`READ_WORKERS`] handles on `path` and gives
//! each a disjoint, round-robined set of layers.
//!
//! A device-only residency (every expert in VRAM, ADR 0045's resident load)
//! has no pool: [`stream_expert_layers`] reads the same layers the same way,
//! each into a buffer of its own, and hands them to the caller to admit, a
//! one-layer queue bounding the RAM it holds ([`stream_staging_bytes`]).
//!
//! A load with a pinned hot set (GitHub #329 item 12) keeps no copy of the
//! pinned records: its pool is laid out without them
//! ([`pool_layout_without`], filled by [`fill_expert_pool_except`]), and
//! [`stream_pinned_records`] reads them alone, a layer's at a time, for the
//! caller to admit to their VRAM slots ([`pinned_staging_bytes`]).

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;

use ignis_artifact::flash_next::{ExpertIndex, Projection as ArtifactProjection};
use ignis_artifact::{ignis, ArtifactFile, Reader};

use super::class::{CatalogMismatch, ClassSet, ExpertCatalog, KClass, Projection};
use crate::expert_format::slot_tag;

/// The calibration selections per (layer, expert) the `.ignis` model `main`
/// records (GitHub #809), for the experts of `catalog`: `None` when it records
/// none, and refused when it records another model's.
pub fn recorded_traffic(main: &Reader, catalog: &ExpertCatalog) -> Result<Option<Vec<u64>>, String> {
    let Some(([layers, experts], counts)) = ignis::expert_traffic(main).map_err(|e| e.to_string())? else {
        return Ok(None);
    };
    if (layers, experts) != (u64::from(catalog.layers()), u64::from(catalog.experts())) {
        return Err(format!(
            "the model's file records the traffic of {layers} layers of {experts} experts, and the model has {} of {}",
            catalog.layers(),
            catalog.experts()
        ));
    }
    Ok(Some(counts))
}

/// How many file handles [`fill_expert_pool`] reads with at once: past this
/// the drive is already saturated (measured 4-6, no further gain, 8+
/// regresses from contention).
const READ_WORKERS: usize = 4;

/// A pool offset meaning "no copy in the pool": a pinned record's
/// (`IGNIS_RESIDENCY_NO_HOST_COPY`).
pub const NO_HOST_COPY: u64 = u64::MAX;

/// The pool as the leaf residency takes it: each projection's slot tag (as
/// `k2`, its format's: [`slot_tag`]) and pool offset in key order (or
/// [`NO_HOST_COPY`]), and the pool's size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolLayout {
    pub k2: Vec<u8>,
    pub offsets: Vec<u64>,
    pub bytes: u64,
}

/// The pool layout of a bound artifact's expert index.
pub fn pool_layout(index: &ExpertIndex) -> PoolLayout {
    let (mut k2, mut offsets, mut bytes) = (Vec::new(), Vec::new(), 0u64);
    for layer in 0..index.layers() {
        for expert in 0..index.experts_per_layer() {
            for projection in ArtifactProjection::ALL {
                let record = index.get(layer, expert, projection).expect("every projection is indexed");
                k2.push(slot_tag(record.format));
                offsets.push(record.pool_offset);
                bytes = bytes.max(record.pool_offset + record.bytes);
            }
        }
    }
    PoolLayout { k2, offsets, bytes }
}

/// The pool layout of a load whose pinned hot set is `pinned` (per key, in
/// key order: [`PinnedExperts::by_key`](super::PinnedExperts::by_key)): a
/// pinned record has no place in the pool ([`NO_HOST_COPY`]) and the others
/// are packed back to back in key order, so the pool is smaller by the
/// pinned bytes. With nothing pinned it is [`pool_layout`]'s, the index's own.
pub fn pool_layout_without(index: &ExpertIndex, pinned: &[bool]) -> PoolLayout {
    if !pinned.contains(&true) {
        return pool_layout(index);
    }
    let (mut k2, mut offsets, mut bytes) = (Vec::new(), Vec::new(), 0u64);
    for layer in 0..index.layers() {
        for expert in 0..index.experts_per_layer() {
            for projection in ArtifactProjection::ALL {
                let record = index.get(layer, expert, projection).expect("every projection is indexed");
                k2.push(slot_tag(record.format));
                if pinned[offsets.len()] {
                    offsets.push(NO_HOST_COPY);
                } else {
                    offsets.push(bytes);
                    bytes += record.bytes;
                }
            }
        }
    }
    PoolLayout { k2, offsets, bytes }
}

/// The host plan's two expert lines (GitHub #857): the **expert pool**,
/// pinned for the load's life, and the layer buffers held while the experts
/// load. An offloaded load's pool holds every projection outside its fixed
/// part `fixed` ([`pool_layout_without`]), and the fixed part's records go
/// from the file to their slots through the buffers
/// ([`pinned_staging_bytes`]). A device-only load (`device_only`, ADR 0054)
/// has no pool: every record streams ([`stream_staging_bytes`]).
pub fn host_expert_lines(
    index: &ExpertIndex,
    catalog: &ExpertCatalog,
    fixed: &super::PinnedExperts,
    device_only: bool,
) -> std::io::Result<(u64, u64)> {
    if device_only {
        return Ok((0, stream_staging_bytes(index)?));
    }
    if fixed.is_empty() {
        return Ok((pool_layout(index).bytes, 0));
    }
    let by_key = fixed.by_key(catalog);
    Ok((pool_layout_without(index, &by_key).bytes, pinned_staging_bytes(index, &by_key)?))
}

/// The residency catalog of a bound artifact: each projection's expert
/// format and each class's record bytes, read off the index (every record of
/// a class has one size). An index of two expert formats is refused by name.
pub fn catalog(index: &ExpertIndex) -> Result<ExpertCatalog, String> {
    let mut slot_bytes = [0u64; KClass::COUNT];
    let mut map = Vec::new();
    let set = index.get(0, 0, ArtifactProjection::GateUp).map_or(ClassSet::Trellis, |r| ClassSet::of(r.format));
    for layer in 0..index.layers() {
        for expert in 0..index.experts_per_layer() {
            let gate_up = index.get(layer, expert, ArtifactProjection::GateUp).expect("every projection is indexed");
            let down = index.get(layer, expert, ArtifactProjection::Down).expect("every projection is indexed");
            for (projection, record) in [(Projection::GateUp, gate_up), (Projection::Down, down)] {
                // Two formats' classes share slots: refused by name before their sizes are compared.
                if ClassSet::of(record.format) != set {
                    return Err(CatalogMismatch::Formats { first: set, other: ClassSet::of(record.format) }.to_string());
                }
                let class = KClass::of(projection, record.format);
                let at = &mut slot_bytes[class.index()];
                if *at != 0 && *at != record.bytes {
                    return Err(format!("{} records of {} and {} bytes", class.as_str(), at, record.bytes));
                }
                *at = record.bytes;
            }
            map.push((gate_up.format, down.format));
        }
    }
    // A class no projection uses still needs a size: one that copies nothing
    // wrong if it were ever asked (it never is).
    for (i, bytes) in slot_bytes.iter_mut().enumerate() {
        if *bytes == 0 {
            *bytes = 16 * (i as u64 + 1);
        }
    }
    ExpertCatalog::with_formats(index.layers() as u16, index.experts_per_layer() as u16, map, slot_bytes)
        .map_err(|e| e.to_string())
}

/// Each layer's `[lo, hi)` byte range in the pool: the min and max of its
/// records' `pool_offset`/`pool_offset + bytes`, indexed by layer. Ranges
/// must be ascending and non-overlapping (gaps between them are fine --
/// nobody reads into them) so each layer's region can be carved off the
/// pool as its own disjoint `&mut [u8]`.
fn layer_pool_ranges(index: &ExpertIndex, pool_len: usize) -> std::io::Result<Vec<(u64, u64)>> {
    let mut ranges = Vec::with_capacity(index.layers());
    for layer in 0..index.layers() {
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for expert in 0..index.experts_per_layer() {
            for projection in ArtifactProjection::ALL {
                let r = index.get(layer, expert, projection).expect("indexed");
                lo = lo.min(r.pool_offset);
                hi = hi.max(r.pool_offset + r.bytes);
            }
        }
        if hi as usize > pool_len {
            return Err(std::io::Error::other(format!("layer {layer} ends at {hi}, past the {pool_len}-byte pool")));
        }
        ranges.push((lo, hi));
    }
    check_ranges_ascending_and_disjoint(&ranges)?;
    Ok(ranges)
}

/// `Err` unless every range starts at or after the previous one's end
/// (ascending, non-overlapping; a gap between two is fine). Split out of
/// [`layer_pool_ranges`] so the check itself -- an invariant of the
/// artifact's own index, not reachable through any public constructor --
/// is still testable on hand-built ranges.
fn check_ranges_ascending_and_disjoint(ranges: &[(u64, u64)]) -> std::io::Result<()> {
    for i in 1..ranges.len() {
        if ranges[i].0 < ranges[i - 1].1 {
            return Err(std::io::Error::other(format!("layer {i}'s pool range overlaps layer {}'s", i - 1)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check_ranges_ascending_and_disjoint;

    #[test]
    fn ascending_ranges_with_a_gap_are_fine() {
        check_ranges_ascending_and_disjoint(&[(0, 10), (10, 20), (25, 30)]).expect("no overlap");
    }

    #[test]
    fn an_empty_or_single_range_is_fine() {
        check_ranges_ascending_and_disjoint(&[]).expect("empty");
        check_ranges_ascending_and_disjoint(&[(5, 9)]).expect("single");
    }

    #[test]
    fn an_overlapping_range_is_refused() {
        let err = check_ranges_ascending_and_disjoint(&[(0, 10), (5, 20)]).expect_err("overlap");
        assert!(err.to_string().contains("overlaps"), "{err}");
    }
}

/// Reads one layer's projections from `file` into `slice`, `slice[0]`
/// standing for pool offset `lo` (the layer's own range, carved from the
/// full pool by [`fill_expert_pool`]): one read for the whole layer where
/// its records sit back to back in both pool and file (the converter's
/// layout), one read per record otherwise.
fn fill_layer<F: Read + Seek>(
    file: &mut F,
    index: &ExpertIndex,
    layer: usize,
    lo: u64,
    slice: &mut [u8],
) -> std::io::Result<u64> {
    let mut read = 0u64;
    let first = index.get(layer, 0, ArtifactProjection::GateUp).expect("a layer has experts");
    let contiguous_in_pool = index.layer_range(layer).filter(|&(start, len)| {
        (0..index.experts_per_layer()).all(|e| {
            ArtifactProjection::ALL.into_iter().all(|p| {
                let r = index.get(layer, e, p).expect("indexed");
                r.pool_offset - first.pool_offset == r.file_offset - start
            })
        }) && first.pool_offset + len <= lo + slice.len() as u64
    });
    match contiguous_in_pool {
        Some((start, len)) => {
            file.seek(SeekFrom::Start(start))?;
            let at = (first.pool_offset - lo) as usize;
            file.read_exact(&mut slice[at..at + len as usize])?;
            read += len;
        }
        None => {
            for expert in 0..index.experts_per_layer() {
                for projection in ArtifactProjection::ALL {
                    let r = index.get(layer, expert, projection).expect("indexed");
                    let at = (r.pool_offset - lo) as usize;
                    let end = at + r.bytes as usize;
                    if end > slice.len() {
                        return Err(std::io::Error::other(format!(
                            "record of layer {layer} expert {expert} ends at {end}, past its {}-byte layer slice",
                            slice.len()
                        )));
                    }
                    file.seek(SeekFrom::Start(r.file_offset))?;
                    file.read_exact(&mut slice[at..end])?;
                    read += r.bytes;
                }
            }
        }
    }
    Ok(read)
}

/// Reads every expert projection of the artifact at `path` into `pool` at
/// its pool offset, [`READ_WORKERS`] layers at a time in parallel (one
/// handle per worker, round-robined over the layers). Returns the bytes
/// read.
pub fn fill_expert_pool(path: &Path, index: &ExpertIndex, pool: &mut [u8]) -> std::io::Result<u64> {
    let ranges = layer_pool_ranges(index, pool.len())?;
    let workers = READ_WORKERS.max(1);
    let mut buckets: Vec<Vec<(usize, u64, &mut [u8])>> = (0..workers).map(|_| Vec::new()).collect();
    let mut rest = pool;
    let mut cursor = 0u64;
    for (layer, &(lo, hi)) in ranges.iter().enumerate() {
        let (_gap, remainder) = rest.split_at_mut((lo - cursor) as usize);
        let (slice, remainder) = remainder.split_at_mut((hi - lo) as usize);
        buckets[layer % workers].push((layer, lo, slice));
        rest = remainder;
        cursor = hi;
    }
    let total = AtomicU64::new(0);
    thread::scope(|scope| -> std::io::Result<()> {
        let mut handles = Vec::new();
        for bucket in buckets {
            if bucket.is_empty() {
                continue;
            }
            let total = &total;
            handles.push(scope.spawn(move || -> std::io::Result<()> {
                let mut file = ArtifactFile::open(path)?;
                for (layer, lo, slice) in bucket {
                    let read = fill_layer(&mut file, index, layer, lo, slice)?;
                    total.fetch_add(read, Ordering::Relaxed);
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().expect("expert pool read worker panicked")?;
        }
        Ok(())
    })?;
    Ok(total.load(Ordering::Relaxed))
}

/// Each layer's `[lo, hi)` in a pool laid out by `layout`, over its records
/// that have a place there: ascending, empty for a layer whose records are
/// all pinned.
fn layout_layer_ranges(index: &ExpertIndex, layout: &PoolLayout, pool_len: usize) -> std::io::Result<Vec<(u64, u64)>> {
    let per_layer = index.experts_per_layer() * 2;
    let mut ranges = Vec::with_capacity(index.layers());
    let mut cursor = 0u64;
    for layer in 0..index.layers() {
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for key in layer * per_layer..(layer + 1) * per_layer {
            let at = layout.offsets[key];
            if at == NO_HOST_COPY {
                continue;
            }
            let r = index.get(layer, (key / 2) % index.experts_per_layer(), ArtifactProjection::ALL[key % 2]).expect("indexed");
            lo = lo.min(at);
            hi = hi.max(at + r.bytes);
        }
        if lo == u64::MAX {
            (lo, hi) = (cursor, cursor);
        }
        if hi as usize > pool_len {
            return Err(std::io::Error::other(format!("layer {layer} ends at {hi}, past the {pool_len}-byte pool")));
        }
        ranges.push((lo, hi));
        cursor = hi;
    }
    check_ranges_ascending_and_disjoint(&ranges)?;
    Ok(ranges)
}

/// Reads `layer`'s records that have a place in `layout` into `slice`
/// (`slice[0]` standing for pool offset `lo`), one read per run of records
/// back to back in both the file and the pool.
fn fill_layer_runs<F: Read + Seek>(
    file: &mut F,
    index: &ExpertIndex,
    layout: &PoolLayout,
    layer: usize,
    lo: u64,
    slice: &mut [u8],
) -> std::io::Result<u64> {
    let experts = index.experts_per_layer();
    let mut read = 0u64;
    // (file offset, pool offset, length) of the run being gathered.
    let mut run: Option<(u64, u64, u64)> = None;
    let mut flush = |file: &mut F, (from, at, len): (u64, u64, u64)| -> std::io::Result<()> {
        let start = (at - lo) as usize;
        let end = start + len as usize;
        if end > slice.len() {
            return Err(std::io::Error::other(format!("a run of layer {layer} ends at {end}, past its {}-byte slice", slice.len())));
        }
        file.seek(SeekFrom::Start(from))?;
        file.read_exact(&mut slice[start..end])?;
        read += len;
        Ok(())
    };
    for key in layer * experts * 2..(layer + 1) * experts * 2 {
        let at = layout.offsets[key];
        if at == NO_HOST_COPY {
            continue;
        }
        let r = index.get(layer, (key / 2) % experts, ArtifactProjection::ALL[key % 2]).expect("indexed");
        run = match run {
            Some((from, start, len)) if from + len == r.file_offset && start + len == at => Some((from, start, len + r.bytes)),
            previous => {
                if let Some(previous) = previous {
                    flush(file, previous)?;
                }
                Some((r.file_offset, at, r.bytes))
            }
        };
    }
    if let Some(last) = run {
        flush(file, last)?;
    }
    Ok(read)
}

/// [`fill_expert_pool`] for a pool laid out by `layout`
/// ([`pool_layout_without`]): every record with a place there read into
/// `pool` at its offset, a run of records back to back in both the file and
/// the pool at a time, [`READ_WORKERS`] layers at a time in parallel. Returns
/// the bytes read.
pub fn fill_expert_pool_except(path: &Path, index: &ExpertIndex, layout: &PoolLayout, pool: &mut [u8]) -> std::io::Result<u64> {
    let ranges = layout_layer_ranges(index, layout, pool.len())?;
    let workers = READ_WORKERS.max(1);
    let mut buckets: Vec<Vec<(usize, u64, &mut [u8])>> = (0..workers).map(|_| Vec::new()).collect();
    let mut rest = pool;
    let mut cursor = 0u64;
    for (layer, &(lo, hi)) in ranges.iter().enumerate() {
        let (_gap, remainder) = rest.split_at_mut((lo - cursor) as usize);
        let (slice, remainder) = remainder.split_at_mut((hi - lo) as usize);
        buckets[layer % workers].push((layer, lo, slice));
        rest = remainder;
        cursor = hi;
    }
    let total = AtomicU64::new(0);
    thread::scope(|scope| -> std::io::Result<()> {
        let mut handles = Vec::new();
        for bucket in buckets {
            if bucket.is_empty() {
                continue;
            }
            let total = &total;
            handles.push(scope.spawn(move || -> std::io::Result<()> {
                let mut file = ArtifactFile::open(path)?;
                for (layer, lo, slice) in bucket {
                    let read = fill_layer_runs(&mut file, index, layout, layer, lo, slice)?;
                    total.fetch_add(read, Ordering::Relaxed);
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().expect("expert pool read worker panicked")?;
        }
        Ok(())
    })?;
    Ok(total.load(Ordering::Relaxed))
}

/// One layer's expert records, read into a buffer of their own for a
/// device-only residency to admit: `keys[i]`'s record sits at `offsets[i]`
/// in `bytes`, keys in key order.
#[derive(Debug)]
pub struct LayerRecords {
    pub layer: usize,
    pub keys: Vec<u32>,
    pub offsets: Vec<u64>,
    pub bytes: Vec<u8>,
}

/// The layers [`stream_expert_layers`] queues between its readers and the
/// caller admitting them.
const STREAM_QUEUE_LAYERS: usize = 1;

/// The RAM [`stream_expert_layers`] holds at most at once: a layer for each
/// reading worker, [`STREAM_QUEUE_LAYERS`] waiting in the queue and one being
/// admitted, each the size of the heaviest layer's slice of the pool layout.
pub fn stream_staging_bytes(index: &ExpertIndex) -> std::io::Result<u64> {
    let ranges = layer_pool_ranges(index, pool_layout(index).bytes as usize)?;
    let heaviest = ranges.iter().map(|&(lo, hi)| hi - lo).max().unwrap_or(0);
    Ok((stream_workers(ranges.len()) + STREAM_QUEUE_LAYERS + 1) as u64 * heaviest)
}

fn stream_workers(layers: usize) -> usize {
    READ_WORKERS.max(1).min(layers.max(1))
}

/// Reads every expert record of the artifact at `path` a layer at a time and
/// hands each layer to `admit`, on the calling thread: what a device-only
/// residency loads from instead of the pool [`fill_expert_pool`] fills. The
/// layers are read as that fill reads them ([`READ_WORKERS`] handles,
/// round-robined) but each into its own buffer, and a queue of
/// [`STREAM_QUEUE_LAYERS`] holds the RAM to [`stream_staging_bytes`]. The order layers arrive in is
/// not fixed. Returns the bytes read; the first read error or `admit` error
/// ends it, the readers stopping at their next layer.
pub fn stream_expert_layers(
    path: &Path,
    index: &ExpertIndex,
    admit: impl FnMut(LayerRecords) -> Result<(), String>,
) -> Result<u64, String> {
    let ranges = layer_pool_ranges(index, pool_layout(index).bytes as usize).map_err(|e| e.to_string())?;
    let experts = index.experts_per_layer();
    let layers: Vec<usize> = (0..ranges.len()).collect();
    let read_layer = |file: &mut ArtifactFile, layer: usize| {
        let (lo, hi) = ranges[layer];
        let mut bytes = vec![0u8; (hi - lo) as usize];
        fill_layer(file, index, layer, lo, &mut bytes).map(|read| {
            let mut keys = Vec::with_capacity(experts * 2);
            let mut offsets = Vec::with_capacity(experts * 2);
            for expert in 0..experts {
                for (p, projection) in ArtifactProjection::ALL.into_iter().enumerate() {
                    let r = index.get(layer, expert, projection).expect("indexed");
                    keys.push(((layer * experts + expert) * 2 + p) as u32);
                    offsets.push(r.pool_offset - lo);
                }
            }
            (read, LayerRecords { layer, keys, offsets, bytes })
        })
    };
    stream_layers(path, &layers, read_layer, admit)
}

/// The keys of `pinned` (per key, in key order) in `layer`, and their bytes.
fn pinned_in_layer(index: &ExpertIndex, pinned: &[bool], layer: usize) -> (Vec<usize>, u64) {
    let experts = index.experts_per_layer();
    let keys: Vec<usize> = (layer * experts * 2..(layer + 1) * experts * 2).filter(|&key| pinned[key]).collect();
    let bytes = keys
        .iter()
        .map(|&key| index.get(layer, (key / 2) % experts, ArtifactProjection::ALL[key % 2]).expect("indexed").bytes)
        .sum();
    (keys, bytes)
}

/// The RAM [`stream_pinned_records`] holds at most at once: as
/// [`stream_staging_bytes`], each buffer the size of the layer with the most
/// pinned bytes; 0 with nothing pinned.
pub fn pinned_staging_bytes(index: &ExpertIndex, pinned: &[bool]) -> std::io::Result<u64> {
    let per_layer: Vec<u64> = (0..index.layers()).map(|layer| pinned_in_layer(index, pinned, layer).1).filter(|&b| b > 0).collect();
    let heaviest = per_layer.iter().copied().max().unwrap_or(0);
    if heaviest == 0 {
        return Ok(0);
    }
    Ok((stream_workers(per_layer.len()) + STREAM_QUEUE_LAYERS + 1) as u64 * heaviest)
}

/// Reads the records `pinned` names (per key, in key order) from the artifact
/// at `path`, a layer's into one buffer of their own, and hands each layer
/// that has any to `admit` on the calling thread, as
/// [`stream_expert_layers`] does with whole layers. Returns the bytes read.
pub fn stream_pinned_records(
    path: &Path,
    index: &ExpertIndex,
    pinned: &[bool],
    admit: impl FnMut(LayerRecords) -> Result<(), String>,
) -> Result<u64, String> {
    let experts = index.experts_per_layer();
    let layers: Vec<usize> = (0..index.layers()).filter(|&layer| pinned_in_layer(index, pinned, layer).1 > 0).collect();
    let read_layer = |file: &mut ArtifactFile, layer: usize| -> std::io::Result<(u64, LayerRecords)> {
        let (keys, total) = pinned_in_layer(index, pinned, layer);
        let mut bytes = vec![0u8; total as usize];
        let mut offsets = Vec::with_capacity(keys.len());
        let mut at = 0usize;
        for &key in &keys {
            let r = index.get(layer, (key / 2) % experts, ArtifactProjection::ALL[key % 2]).expect("indexed");
            file.seek(SeekFrom::Start(r.file_offset))?;
            file.read_exact(&mut bytes[at..at + r.bytes as usize])?;
            offsets.push(at as u64);
            at += r.bytes as usize;
        }
        let keys = keys.into_iter().map(|key| key as u32).collect();
        Ok((total, LayerRecords { layer, keys, offsets, bytes }))
    };
    stream_layers(path, &layers, read_layer, admit)
}

/// Reads `layers` with `read_layer` on [`READ_WORKERS`] handles at most,
/// round-robined, and hands each to `admit` on the calling thread through a
/// queue of [`STREAM_QUEUE_LAYERS`]. Returns the bytes read; the first read
/// error or `admit` error ends it, the readers stopping at their next layer.
fn stream_layers(
    path: &Path,
    layers: &[usize],
    read_layer: impl Fn(&mut ArtifactFile, usize) -> std::io::Result<(u64, LayerRecords)> + Sync,
    mut admit: impl FnMut(LayerRecords) -> Result<(), String>,
) -> Result<u64, String> {
    let workers = stream_workers(layers.len());
    let (tx, rx) = mpsc::sync_channel::<std::io::Result<(u64, LayerRecords)>>(STREAM_QUEUE_LAYERS);
    thread::scope(|scope| -> Result<u64, String> {
        for worker in 0..workers {
            let tx = tx.clone();
            let read_layer = &read_layer;
            scope.spawn(move || {
                let mut file = match ArtifactFile::open(path) {
                    Ok(file) => file,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                for &layer in layers.iter().skip(worker).step_by(workers) {
                    let message = read_layer(&mut file, layer);
                    let failed = message.is_err();
                    // The receiver is gone once the caller's admit failed: stop.
                    if tx.send(message).is_err() || failed {
                        return;
                    }
                }
            });
        }
        drop(tx);
        let mut total = 0u64;
        for message in rx {
            let (read, records) = message.map_err(|e| format!("read the expert records: {e}"))?;
            total += read;
            admit(records)?;
        }
        Ok(total)
    })
}
