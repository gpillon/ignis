# The KV tiers under pressure: a page shortage, a live move, KV-disk (ADR 0045)

How an admission that finds the KV pool short gets its pages, how a live
sequence moves down a tier and comes back, and how KV-disk stores what it is
given. ADR 0045 is the decision record: reservations are whole, only an
admission moves a live sequence, rank gates the victim, no work is lost. This
page is the map across the modules that carry it out; each rule is stated in
full beside its code, in the place named here.

| Module | What it holds |
|---|---|
| `crates/core/src/admission.rs` | `Rank`, the page shortage's victim order (`page_shortage_victims`) |
| `crates/core/src/concrete.rs` | the admission's passes: `reclaim_retained`, `make_room`, `snapshot_and_evict`, `restore_pass`, `disk_pass` |
| `crates/core/src/prefix.rs` | what a prefix chain gives back (`links_let_go`) |
| `crates/core/src/host.rs`, `crates/core/src/disk.rs` | the KV-RAM and KV-disk ledgers, one eviction order held twice |
| `crates/runtime/src/lib.rs` | `TransferPace`, the leaf's windowed transfer (`snapshot_window`, `restore_window`, the fences) |
| `crates/runtime/src/disk_transfer.rs`, `crates/runtime/src/kv_disk.rs` | KV-disk's transfers, and its files and IO threads ([the file's layout](../formats/kv-disk-file.md)) |

## A need for pages

The triggers are reactive (ADR 0023): the one trigger is an admission
materializing its reservation. A restore never triggers anything. The need is
met in this order, each step only as far as the one before fell short:

1. Free pages.
2. Retained state on the device, given up first (the first-victim pass), what
   a decision has kept for a step still to come last of it.
3. What requests still waiting for their admission claimed, when they rank
   below the entry ([below](#a-waiting-claim)), a KV-disk checkpoint's
   restore under way or landed last of them.
4. A live sequence that ranks below the requester, moved down a tier at a
   round or chunk boundary: into KV-RAM, else straight to KV-disk when KV-RAM
   cannot take it. Among the eligible, `Agent` goes before `Interactive`, then
   a sequence not in the decode round (a prefilled request waiting for a lane,
   a half-prefilled one at a chunk boundary) before a lane holder, then the
   latest-submitted: every decode lane carries the same use tick, so least
   recently used among them would reduce to lane id. Never the requester, a
   sequence mid-transfer, or one the admission machine protects: a protection
   donor, a lane reserved for an earlier `Interactive` request.
5. Nothing left: the admission waits in the queue, held as `make_room` already
   holds a head, and is admitted when room frees.

On an admission nothing is given up unless steps 2 to 4 together cover the
need: otherwise no retained state or claim is given up and nothing moves,
since what moved would only come back into the room it left. When they do,
step 2 goes first, until the entry fits (`reclaim_retained`), except for an
entry short of a resident slot where steps 2 and 3 alone do not make the whole
room (`bets_make_room`): retained state holds no slot, so the gate skips the
pass, the move of step 4 that frees the slot goes first (`make_room`), and
step 2 gives up only the pages the move leaves short (GitHub #790). The test
(`room_can_be_made`) runs before anything is given up and counts all that
would come back once steps 2 to 4 had all gone. Step 2 alone, a claim beside
it, or `make_room`'s first move each needs that room, so an entry it turns
away could not have entered in that advance. It is `make_room`'s own count,
and step 4 counts only the moves that can start in that advance
(`victims_that_can_move`, `move_could_start`, read without side effects):
none while a move is under way or moves are paused after a failed copy, and
none from the first victim whose blob no tier below takes (`disk_takes_live`
for one KV-RAM cannot hold: a disk taking writes, with room in its ledger
and on its volume above the margin). Nor the next victim when KV-RAM has no
room for it now and its move would wait: for a blob on its way out of
KV-RAM, or behind a write for retained state that does not give way to it;
nor when the room would need a live snapshot sent down from KV-RAM and the
disk takes neither that snapshot nor the victim's own blob. Where a volume
at its margin is what stops a move that the disk's ledger alone would have
let make the room, the admission tells the refusal (`CanMove::VolumeRefuses`,
`refuse_disk_write`), once per entry into the refusing state as a write's
own refusal is told (GitHub #766). The disk is read for each victim beside
the files of the victims before it, so a pair of files the volume takes
singly and not together makes no room (GitHub #920).

Once `room_can_be_made` holds, the room it counted for the victims the need
takes, those up to the first that covers it with the ones before it, is the
**counted room** (`hold_counted_room`, `CountedRoom`), held to the end of the
advance: their files in the disk's ledger and on its volume (GitHub #920), and
the next victim's bytes in KV-RAM where the count found its room there as
KV-RAM stands (`kv_ram_has_room`, GitHub #921) or as the write for retained
state giving way to it makes it (`retained_write_gives_way`, GitHub #922),
until that move takes them
(`let_go_counted_kv_ram`), on a load without KV-disk too. These reads see it
as taken (`counted_room_beside`): every write for retained state
(`demote_retained` for `RoomFor::Retained`, a write ahead among them, and room
standing's plan, `room_plan`), every push of retained state into KV-RAM
(`make_kv_ram_room_for_retained`), and other entries' counts, which read its
files (`victims_moving`). These read it as the entry's own moves' room, and
read none of it: the entry's own count and `make_room`'s recount after step 2,
every live write (`spill_to_disk`, `demote_live`), every demotion for a live
move's KV-RAM room (`RoomFor::Live`), and the move's own KV-RAM reads
(`kv_ram_has_room`, `make_host_room_for_bytes`). That is narrower than GitHub
#920's "every other read": a live write or a `RoomFor::Live` demotion reads
none of it whichever move it serves, the lane deal's (`try_evict_for_head`,
which counts nothing) among them, since the disk writes one spill at a time,
so a counted file is never counted twice, once in the hold and once as the
write under way. So a write for other retained state that step 2 would start
into it does not start, and the KV-RAM blob it would send down is given up
instead, as one the disk ranks below its lowest file is; a write ahead it
turns away keeps its blob, and room standing plans again once the room is let
go. That turn-away is no refusal of the volume's: it is not told. A checkpoint
or prefix step 2 gives up takes KV-RAM room only beside the counted bytes,
made out of the entries ranking below it as any push makes it, and where they
leave it no room it is given up with nothing given up or sent down for it (ADR
0045). Of a move the write for retained state gives way to, a push placed in
the free bytes, giving nothing up, reads as taken only the bytes the retained
state departing does not make, where that state is still KV-RAM's next victim
and ranks below the push, so stays next (`counted_kv_ram_beside_departure`,
GitHub #918); a push ranking below it would be the next victim itself, and
reads them all. The cost: under
pressure more retained state is given up instead of moving down a tier, among
it a checkpoint that would have moved into KV-RAM while the move waited for
its file, and a move that passes these tests and still does not start, a copy
or a file that fails, has cost the retained state given up in that advance.
The hold lasts one advance: of two disk-bound victims the second moves in a
later advance, one move at a time, and a write for retained state started in
between can still take its volume. With no write for retained state under
way, a retained next victim whose departure makes a move's KV-RAM room counts
no file (`move_could_start`), so its file and a disk-bound victim's can be
passed as a pair the volume then refuses: the first is written by its
`RoomFor::Live` demotion, which reads none of the counted room, the second is
turned away in a later advance, and what was given up for the entry is lost.
That residue is stated, not fixed. Only the next victim's KV-RAM room is
counted, the one the count reads, and only where KV-RAM has it now or a write
for retained state gives way to make it: other room the move waits for, or
makes by giving retained state up, holds no bytes. And the
KV-RAM bytes are bytes, not a span: a blob that fits beside them can still
take the arena span the move needed (`host_blob_fits`), and the move can then
still wait.

A claim
that makes the room alone goes before anything moves. A shortage of lanes is a
different path with its own order (`evict_one_victim`): there a lane holder
goes before a lane-less request, since moving a lane-less request frees no
lane.

## What a victim frees

A victim counts as freeing its reservation and the pages of its prefix chain
that only retained state, the waiting claims below the requester and the other
victims hold beside it (`PrefixCache::links_let_go`). A request that publishes a
shared prefix, or lends the pages below its opener at its capture, hands those
pages to the prefix cache and its reservation shrinks by them; counted by its
reservation alone, a need that only those pages would cover moved nothing and
waited behind a request that could have moved: every 27B request that
published a head, and every Flash-Next one that captured. The chain changes
what a victim counts as freeing, never which victims are eligible or their
order ([step 4](#a-need-for-pages)).

- The victims are counted together, in one pass over the device's chains: a
  link counts once all of its holders let go, but for the links above it that
  go too, each holding one reference on it. Its holders here are the victims
  standing on it, retained state (the device checkpoints standing on it and
  its own retention) and the waiting claims below the requester. Anything else
  keeps it, and every link below it: a live claimant that is not a victim, or
  the claimant of a checkpoint not yet built from that does not rank below the
  requester.
- What the victim published, what it lent and what it claimed from a finished
  request count alike: a moved sequence comes back owning all of its pages.
- A link two victims share counts once both have moved, and never twice; so
  does a block a victim frees once the retained link beside it goes.
  `make_room` and the test before the first-victim pass read the same count.
- The chains are read only on an advance where an admission is short of pages,
  and only when the victims' reservations alone fall short: one pass over the
  prefix cache's entries.
- The move lands, then the first-victim pass frees the chain. A move a window
  at a time ends in a later advance; until its last window lands the victim
  keeps its pages and its chain, and no advance judges the need covered. In the
  advance it lands the victim's references drop, and the admission's own
  first-victim pass gives up the retained state left holding the chain. On a
  synchronous backend, such as the mock, the move completes in the call and
  that pass follows at once.

## A waiting claim

A request waiting for its admission holds what it claimed: a reference on the
shared prefix it resumes from, and the device checkpoint it chose, tail page
included, until its first chunk copies it. That room is neither retained
state nor a live sequence; while it yielded to nothing, an entry ranked above
the claimant waited for it, the claimant waited behind that entry, and nothing
ran again.

- For an admission, or a moved sequence coming back, the claims below it go
  after retained state, the lowest-ranked claimant first, each only if its
  going gives pages back: alone, or, where claims stand together on a link,
  with the others below the entry. A claim on a live sibling's prefix, or on a
  block that a checkpoint another claim keeps chains over, frees nothing and
  stays.
- A claim goes only for an entry that ranks above its claimant: a moved
  sequence never takes the claim of a waiting request above it. A need that
  fits takes no claim, and no claim goes for an entry that would wait anyway.
- The claimant starts over (`Request::give_up_claim`): its reservation is its
  whole bound again, and it looks again for state to resume from when it next
  comes up. The checkpoint it chose may have gone to KV-RAM, from where it
  comes back past the restore floor, or it prefills.
- A claim reports its reuse, its tokens and its hit with the chunk that lands
  it, so `cached_tokens`, the request log's reuse and the hit count say only
  what a request resumed from.
- A claim on a KV-disk checkpoint holds its claimant's whole bound and a
  resident slot from its restore's start (`materialize`) to its first chunk,
  the restore under way or its sequence landed (`disk_claims_below`, GitHub
  #789). For an admission it goes last of the claims, the lowest-ranked
  first, and wholly (`yield_disk_claim`): a restore under way is abandoned at
  the backend, a landed sequence released, and the file stays for the
  claimant's next look, which reads it again or, if it went, prefills. It goes
  first when the entry is short of a resident slot, which no other bet gives
  back, retained state included: where the bets make the room
  (`bets_make_room`), the gate leaves its first-victim pass to `make_room`,
  which yields one such claim a slot short (`yield_disk_claims_for_slots`)
  before anything else goes. The test before the first-victim pass counts
  its bound and slot with the rest. A moved sequence coming back does not
  take it: the claimant, once landed, enters as it is, and the sequence comes
  back after it. Nor does an overtake, which enters only where room is free:
  while the prefill lane's holder prefills, an entry that needs the claim's
  room waits for that prefill either way, and the claimant, once landed, may
  overtake meanwhile; the entry takes its room at the next fresh batch's
  gate, where a claimant live by then may be moved like any sequence below
  it. An entry that takes a claim in a pass ends the pass's fresh set at
  the claimant (`claim_and_admit`), whose cut was made for the shorter span.
- The count is exact over chains (`PrefixCache::links_let_go`): every link
  that nothing else holds once retained state and the claims all let go, a
  head two claims reach through links of their own included. So a device that
  holds only retained state and waiting claims always gives one bound its
  room. It is read only on an advance where an entry is short of pages after
  retained state was given up.

## A move through KV-RAM

On a leaf with a transfer stream, which both leaves have, a move goes a window
at a time; the synchronous whole-blob call remains for a backend without one,
and for retained state.

- A move out copies the sequence straight into its arena span. The victim
  keeps its pages, its resident slot and its lane, in no round, until the last
  window lands, and only then is released.
- A move in draws its sequence at the start, charged, and is schedulable once
  its last window lands.
- A cancel abandons the move after its window in flight.
- One move each way at a time, and none onto the device beside a disk restore:
  a disk restore and a KV-RAM one never share the link.
- A failed move off the device pauses moves off it for a moment
  (`KV_RAM_MOVE_BACKOFF`), so the victim decodes instead of retrying the same
  copy every advance.
- The pace is `TransferPace`: one window in flight each way, a new one at most
  once an advance, constants and not flags. Flash-Next's windows are sized so
  that the copies leave a round's time outside its expert stall where it was;
  the 27B moves in one window, since its decode puts nothing on the link. The
  same pace feeds a KV-disk restore and slices a KV-disk spill's copies off the
  device.
- The bound a move in is held to is the transfer's, its rounds' time outside
  the expert stall (the owner's): what those rounds miss of the expert cache
  is the text they generate, not the move, and the rounds after a restore are
  held to a same-text unmoved run
  ([the finding](../findings/2026-10-08-expert-misses-after-a-move-are-the-text.md)).
  A move out runs against the direction of Flash-Next's expert stream and a
  move in shares it
  ([measured](../findings/2026-10-08-live-move-pcie-contention.md)).
- The whole-blob copy runs at the link's speed: Flash-Next's block keys go a
  run of pages per copy, where a page at a time held it to a fraction of that
  ([measured](../findings/2026-10-08-live-moves-windowed.md)).

## Entry

Restores and admissions share one rule (`restore_pass`, `make_entry_room`):
a sequence enters when its whole reservation fits beside the room held for
every entry that outranks it and still waits, and entries are taken in rank
order. So a moved sequence comes back before any newcomer that ranks below it,
and a stream of short newcomers cannot keep it out; a newcomer that moved
sequences for its room keeps that room while it waits for the last move. A
newcomer restoring a checkpoint from KV-disk keeps its room too, until a
newcomer ranked above it takes it at a fresh batch's admission
([a waiting claim](#a-waiting-claim)). A
restore moves nothing live: it takes free room, with retained state and the
claims below it given up when that is what makes the room. A live blob has no
restore floor; it comes back whenever room returns. A retained prefix coming
back from KV-RAM for the request that matched it (`return_prefix`) takes free
room and retained state alone, and gives retained state up only when free
pages and all of it could hold the prefix together: its request looks again
on every advance it waits, and a return that cannot fit gives nothing up.

## KV-disk

- **Lazy, one push ahead.** A blob reaches the disk only when the tier above
  gives it up, never as a copy of state still resident, and only from a
  snapshot point, with one exception: room standing for the device's next
  push (below).
- **Room standing in KV-RAM** (`keep_room_standing`, GitHub #828). A
  checkpoint the device pushes into a full KV-RAM needs the room a write to
  the disk makes, and the write's blob keeps its bytes until its file
  commits, so a push that has to start the write itself finds no room and
  gives its checkpoint up (`make_kv_ram_room_for_retained`). So at the end of
  every advance, once the device has no retained slot free, the scheduler
  plans the room for the checkpoint the next publish or capture would push
  (`CheckpointPool::retained_slot_victim`, the slot path's pick: class, then
  least recently used) in that push's own order (`retained_room_order`: the
  entries that free the bytes, then the next ones while no span is long
  enough), and starts the write of the first entry the push would write
  (`first_room_write`): a retained prefix before it, which the push gives up
  without a write, is passed over, and one passed over while the room waits
  only on a span stops the plan, since the arena answers that only once the
  prefix is gone. The write deletes the files ranking below its blob, as the
  push's own write would (`RoomStanding::Displacing`, the default): a long
  session fills the ledger with such files, and a write that deleted none
  would keep no room standing from then on: on such a ledger the bench's
  replay resumed 2 of 5 re-sent prompts, against 5 of 5
  ([the finding](../findings/2026-12-05-room-standing-in-kv-ram-keeps-the-checkpoints-a-re-sent-agent-prompt-resumes-from.md)).
  The push then finds the room and
  spills at once. KV-RAM gives nothing up ahead of the push: a write refused,
  busy, given way or failed leaves its blob there, and what the push gives up
  it gives up under the rules above. A plan that started no write, or whose
  write failed, is made again only once the next push or what KV-RAM and the
  disk hold changes (`RoomPlan`), so a refusing volume is not asked every
  advance. Not covered, and so under those rules: a second push before the
  write lands (the publishes and captures of a batch landing in one advance,
  or a short prompt's publish and capture in one chunk); a push from the
  first-victim pass (page pressure, least recently used alone), which may
  pick another checkpoint; a retained prefix the slot path pushes, which
  nothing plans for; and a first checkpoint the disk will not take, a ledger
  whose files rank at or above it among the reasons, which holds the room
  back until it goes. While the device's slots are full, KV-RAM so holds up
  to one blob less, and the disk that blob more; a blob written ahead that
  saves fewer tokens than the disk's restore floor is never read back from
  the disk, so its reuse ends one push early.
- **The ledger** (`crates/core/src/disk.rs`) is a byte ledger walked in the
  eviction priority's order. On a load with the tier, a checkpoint leaving
  KV-RAM moves to the disk and a retained prefix leaving it is discarded;
  leaving the disk is a discard, in KV-RAM's order. A spill
  displaces only what ranks below it, and a live blob is never discarded for
  room.
- **One file per blob**, in a directory the process owns: the filesystem
  places the files, so there is no span to fit, unlike the pinned arena's
  first-fit.
- **A spill from the device** keeps the victim's pages until its file is
  committed, so a failed write leaves it intact and the request that wanted
  the room keeps waiting. A spill from KV-RAM writes straight from the arena
  span, with no staging.
- **A write for retained state gives way to a live move.** The tier writes
  one file at a time, and a write holds back a live move only when it makes
  that move's room (`Spill::makes_live_room`): a retained blob KV-RAM sends
  down for a live victim does, and counts as the move under way
  (`moving_out`, `RoomFor::Live`). One sent to make room for other retained
  state does not. A live move that has to go to the disk (`spill_to_disk`)
  withdraws it (`give_way_to_live_move`, `Compute::disk_withdraw`), once the
  disk is known to take the live blob then: its ledger read with that write's
  charge lifted (`disk_takes_live`), and its volume beside every file being
  written now (`Compute::disk_fits`), whose refusal leaves the write to carry
  on and is told as any other. The withdrawn write's windows not yet written
  are dropped, so the live move waits behind at most the one being written,
  and the blob stays in KV-RAM: the backend puts its span back once that
  window drains and then reports the spill failed, and until then the blob
  is out of every ranking (`withdrawn`). A move into KV-RAM
  short of room waits for that write when its commit makes the room, since
  any demotion the move could start would wait behind it, and when the room
  needs that commit and the next victim's departure both. Where the commit
  would not make the room and the departure of KV-RAM's next victim would,
  with the blob staying, the write gives way to it
  (`retained_write_gives_way`): to a live snapshot's demotion once the disk
  is known to take the snapshot then, its ledger and its volume (GitHub
  #766); and to retained state's departure either way it leaves (GitHub
  #922): its file goes to the disk where the disk takes it then, ranked
  above its lowest file in the ledger with the write's charge lifted and on
  the volume, and it is given up where not, as any retained victim is. That
  file belongs to the move, and the count counts it in the
  [counted room](#a-need-for-pages) where it reads the disk taking it. It
  reads the disk beside other entries' counted room, which the demotion does
  not, and the volume beside the write's file still under way, which the
  backend may have let go by the time the demotion asks: a file the count
  counted none for can still be written.
  The blob stays as above, and since it
  does not leave, the room never waits for its span. The admission counts
  neither a move the disk would not take nor one that waits, as KV-RAM and
  the disk stand when it counts: step 2 runs after the count, and starts no
  write for retained state into the disk room the count held, nor takes the
  KV-RAM bytes it held (the [counted room](#a-need-for-pages), GitHub #920,
  #921).
- **A restore goes straight to the device**, never through KV-RAM. A live
  blob's file is deleted once it is restored; a retained blob's file stays,
  because a claim never consumes (ADR 0029). The restored request rejoins, a
  lane or its prefill, at the first advance after its last window lands. A
  retained match on disk is taken only when it beats the best match on the
  device and in KV-RAM by the restore floor (`kv_disk.restore_floor_tokens`), so a
  tie goes up.
- **IO** is unbuffered and positional, on the tier's own two threads, a
  request each: that gives the overlap without completion ports, which would
  need a `windows-sys` release that does not build on the development host's
  windows-gnu toolchain. Windows move through a pinned staging of two, one
  crossing PCIe while the other is written or read. The model thread issues a
  window's copy on the transfer stream between steps and polls for it at the
  next advance; it never waits on the disk or on a copy, and pays a few
  microseconds per window to issue a copy and poll it. A spill from KV-RAM
  crosses no link, so its windows go to the writer together when it starts
  (GitHub #828), each its own request, so the n-gram gate and a withdrawal act
  between them; it runs at the disk's speed, not a window an advance. Every
  IO request of a transfer calls the waker the scheduler handed the backend
  (`Compute::set_transfer_waker`) as it ends, and the engine advances once on
  it (`Command::Wake`), so a KV-RAM spill's header is queued and its commit
  settled with no request running and no poll, and a window of one waiting
  for a staging slot goes out once the request holding the slot ends. The
  waker holds the command channel weakly, so it keeps no engine alive.
- **The n-gram table goes first.** While a prefill's n-gram gather is pending
  the tier issues no new request; one already issued finishes its window.
  Decode gathers do not hold the tier: they are small, and each of the
  tier's two threads runs one request at a time, a write from KV-RAM's
  windows queued one after another.
- **A write that fails, or that would cross the volume's margin, is refused**
  and the blob stays where it was; the tier then takes no new write for a
  moment (`KV_DISK_WRITE_BACKOFF`).

## Alternatives not taken

- **Synchronous KV-RAM moves**, the first design, which assumed the link's
  full speed. Measured, a move of a whole Flash-Next sequence stalled every
  lane for its length
  ([live moves a window at a time](../findings/2026-10-08-live-moves-windowed.md)).
- **A move in's window waited for between rounds**, tried. It costs the
  window's copy time on every round and saved nothing measurable beside it.
- **One preallocated arena file for the disk.** NTFS zero-fills up to any
  write past the valid data length, and writing the whole budget at start
  takes seconds.
- **Staging a whole blob in pageable RAM.** More than a gigabyte at a time, on
  a host that cannot spare it.
- **Restoring disk to KV-RAM to device.** It needs arena room the host does
  not have, and it is still one PCIe crossing.
- **Copying KV-RAM's lowest blobs to the disk while they stay in KV-RAM**,
  so a push drops a copy at once. A state in two tiers breaks the one tier
  each entry is ledgered in, and on the card a hit from the disk past its
  restore floor costs the first token what a hit from KV-RAM does.
- **SHA-256 per blob**: see [the file's layout](../formats/kv-disk-file.md).

The sizes and rates are in
[the disk's arithmetic](../findings/2026-10-07-kv-disk-arithmetic-on-the-rtx-5090-host.md).

## Where a move is counted

A live move is counted where it lands: into KV-RAM it is
`ignis_kv_cache_evictions_total`, straight to disk
`ignis_kv_disk_spills_total{from="device"}`. `ignis_kv_ram_evictions_total`
stays "dropped and lost": a demotion to disk is not one, so on a load with
KV-disk, where a KV-RAM live victim goes to disk instead, it stays at zero.
