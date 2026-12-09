//! The counted room (GitHub #920, #921, ADR 0045): the room an admission's
//! count found for its live moves, held from the count to the end of that
//! advance, so the retained state the admission gives up cannot spend it
//! (`GLOSSARY.md`, `docs/design/kv-tiers-and-live-moves.md`).

use std::time::Instant;

use crate::disk::DISK_IO_ALIGNMENT;
use crate::host::{KvRamVictim, RetainedBlob};
use crate::types::{RequestClass, RequestId};

use super::ConcreteScheduler;

/// The room an admission's count counted for its live moves (GitHub #920,
/// #921, ADR 0045): file bytes on the disk, each file's room in its ledger
/// and on its volume, and bytes in KV-RAM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct CountedRoom {
    pub(super) disk: u64,
    pub(super) kv_ram: u64,
    /// The retained state whose departure makes the room of the move into
    /// KV-RAM counted in `kv_ram`, where the write for retained state gives
    /// way to it (GitHub #922): its bytes make part of that room, not the
    /// free bytes alone (GitHub #918).
    pub(super) departing: Option<RetainedBlob>,
}

impl CountedRoom {
    pub(super) fn add(self, other: Self) -> Self {
        Self {
            disk: self.disk + other.disk,
            kv_ram: self.kv_ram + other.kv_ram,
            departing: self.departing.or(other.departing),
        }
    }
}

impl ConcreteScheduler {
    /// Hold the room `entry`'s count counted for its live moves, `room`, as
    /// the counted room (GitHub #920, ADR 0045), in place of any it counted
    /// before in this advance. From the count to the end of the advance every
    /// write for retained state, and every other entry's count, reads its
    /// files as taken ([`Self::counted_room_beside`]). `entry`'s own count and
    /// `make_room`'s recount after its first-victim pass read none of them,
    /// nor does a live write or a demotion for a live move's KV-RAM room,
    /// whichever move it serves: the disk writes one spill at a time, so a
    /// counted file is never counted twice. So a write for retained state
    /// that pass would start into it does not start, and the move counted
    /// goes. GitHub #921: every push of retained
    /// state into KV-RAM reads its KV-RAM bytes as taken
    /// ([`Self::make_kv_ram_room_for_retained`]) until the move takes them
    /// ([`Self::let_go_counted_kv_ram`]), but for the bytes a departure makes
    /// (GitHub #918); the move's own reads, the count's and its room's in
    /// KV-RAM, read none of them.
    pub(super) fn hold_counted_room(&mut self, entry: usize, room: CountedRoom) {
        let owner = self.requests[entry].id;
        self.counted_room.retain(|&(counted_by, _)| counted_by != owner);
        if room != CountedRoom::default() {
            self.counted_room.push((owner, room));
        }
    }

    /// Whether `victim`'s move went into KV-RAM, so took the bytes the
    /// counted room held there for it (GitHub #921): its snapshot is in
    /// KV-RAM, or on its way in.
    pub(super) fn moved_into_kv_ram(&self, victim: RequestId) -> bool {
        self.host.contains(victim) || self.kv_ram_out.as_ref().is_some_and(|out| out.request == victim)
    }

    /// The move `entry`'s count counted into KV-RAM took the bytes the
    /// counted room held for it there (GitHub #921): they are KV-RAM's own
    /// now, so the counted room lets them go, and holds its files on.
    pub(super) fn let_go_counted_kv_ram(&mut self, entry: usize) {
        let owner = self.requests[entry].id;
        if let Some(&(_, room)) = self.counted_room.iter().find(|&&(counted_by, _)| counted_by == owner) {
            self.hold_counted_room(entry, CountedRoom { kv_ram: 0, departing: None, ..room });
        }
    }

    /// The counted room in this advance that is not `entry`'s own (GitHub
    /// #920, #921); `None` for all of it, as a write for retained state and a
    /// push into KV-RAM read it.
    pub(super) fn counted_room_beside(&self, entry: Option<RequestId>) -> CountedRoom {
        self.counted_room
            .iter()
            .filter(|&&(counted_by, _)| Some(counted_by) != entry)
            .fold(CountedRoom::default(), |sum, &(_, room)| sum.add(room))
    }

    /// The KV-RAM bytes of the counted room a push of retained state,
    /// captured by `owner` and last used at `used_at`, reads as taken where
    /// the free bytes take it, giving nothing up (GitHub #918): of a move the
    /// write for retained state gives way to, only those the departure making
    /// its room does not make, where the retained state departing is still
    /// KV-RAM's next victim and ranks below the push, so stays next once the
    /// push is in; of any other move, all its bytes. A push ranking below it
    /// would be the next victim, whose departure does not make the room.
    pub(super) fn counted_kv_ram_beside_departure(&self, owner: RequestClass, used_at: Instant) -> u64 {
        let now = self.now();
        let next = match self.host.peek_for_live(now) {
            Some(KvRamVictim::Retained(entry)) if self.host.retained_ranks_below(entry.blob, owner, used_at, now) => {
                Some(entry)
            }
            _ => None,
        };
        self.counted_room
            .iter()
            .map(|(_, room)| match &next {
                Some(entry) if room.departing == Some(entry.blob) => room.kv_ram.saturating_sub(entry.bytes),
                _ => room.kv_ram,
            })
            .sum()
    }

    /// [`crate::scheduler::Compute::disk_fits`] for a file holding a blob of `bytes` beside
    /// `beside` file bytes counted for other files (GitHub #920). A file is
    /// whole alignment units, its header page one of them, so those bytes
    /// added to the blob add exactly as much to its file.
    pub(super) fn disk_fits_beside(&self, bytes: u64, beside: u64, freed_file_bytes: u64) -> bool {
        debug_assert_eq!(beside % DISK_IO_ALIGNMENT, 0, "counted bytes are whole files");
        self.compute.disk_fits(bytes.saturating_add(beside), freed_file_bytes)
    }
}
