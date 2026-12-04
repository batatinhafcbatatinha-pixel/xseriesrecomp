# Coherence between the title's memory and the card: where the newest bytes are decides how they are used

Status: design and diagnostics (branch `w15/coherence`). Nothing here changes the default path. Each step lands
behind its own switch, falls back to today's path when unsure, and is checked against today's model by a
differential mode before it is measured.

## What today's model does (per submission)

1. Every range a shader may write (declared UAV ranges) has a *copy*: a card side, and a CPU side or snapshot used as
   the reference (`crate::shadow::Shadow`).
2. After the card ran the submission, a compare pass hashes every 64 KiB piece of those ranges (`CARD_COMPARE` in
   `host.rs`, planned in `Host::card_before`); pieces whose hash changed are fetched over the bus by copy commands
   (`relay_card_back`) and merged into title memory on the relay thread (`relay_land`, `crate::land`), only then is
   the title told (its fences signalled behind the landing).
3. What the CPU (title or runtime) wrote goes up as changed runs before the next submission (`host/send.rs`).
4. A CPU step of ours that reads title memory a flight may write (a title buffer copy done on the CPU, a fill of
   upload memory, a texture) waits for that flight and its landing (`late_blocked`, settle reason `WHY_READ`).

Measured in the current configuration (notes kept outside the repository): ~16 flights land in ~10 landings a
frame; 634 pieces, 21 MB put into title memory; the relay thread spends ~42 ms a frame landing (choosing pieces 6.7,
fetch 11-14 with ~200 copy commands, merge 13 on 3 threads, read-backs and telling the title ~4.5). The submit
thread's settles: ~21 ms a frame in a diagnostic build, of which ~11.6 ms wait for the card to finish the flight
(card busy), ~7.7 ms are the landing's CPU work and ~1.8 ms locks. The card is busy during most settles, so the
frame (GPU-bound, ~89 of 93 ms busy) gains from this front only what leaves the card (compare passes, fetch copies,
sends) and the card's idle time; less CPU preparation helps once the card has slack.

## Why the earlier attempts failed

- **Lazy landing** (`VICTORY_LAND_LAZY`, `host/lazy_land.rs`): pieces were fetched one at a time when touched; 352
  fetches a frame, each with its own list and fence wait, 345 ms a frame.
- **GPU-resident pieces** (`VICTORY_GPU_RESIDENT`, `host/gpu_owned.rs`): a piece the card wrote stayed on the card
  until the CPU touched it; any touch demoted it (fetch, merge, back to the old path). 479 of ~630 pieces a frame
  were demoted. The census of who touched (`VICTORY_GPU_RESIDENT_WHO`) shows half the touches were the runtime's
  own reads (the largest: `Shadow::merge_under_writes_atomic` bringing a held piece down to merge a CPU write into
  it), and 701 of the title's 825 touches were *writes* (the old bytes not needed, or needed only around a partial
  write); 486 touched only a neighbour's bytes in the same 64 KiB block (false sharing). Guards and faults per
  access cost +35-50 ms of preparation.
- **GPU copies** (`VICTORY_GPU_COPIES`): copies and merges done on the card, readback on demand; the card path almost
  never fired (decided in a pass that missed blocks taken later; then ~0 sources found on the card).

The common error: a single bit "the card holds it" per 64 KiB block, cleared by *any* CPU access of the block,
including the runtime's own internal reads and writes that do not need the old bytes.

## The model proposed

Per region (64 KiB block, split into 4 KiB pages and 32-byte runs where known):

- **Versions.** `card_version` (bumped when a landing finds the card side changed, or a write mark says a shader
  wrote it) and `cpu_version` (bumped when the title or the runtime writes title memory there). The newest side is
  the one with the higher version; equal means both valid. Kept per page in a flat table indexed like the guards.
- **Consumers ask for a side, not for a landing.**
  - The card (a draw or a copy step of ours) reading a region whose newest side is the card: nothing comes down.
  - A copy over the same title memory (overlapping representations): refreshed card to card by a copy command
    (item 2), not through title memory and the send path.
  - A CPU step of ours (title buffer copy, fill of upload memory, texture upload) whose *source* is newest on the
    card: done on the card (copy command, or the existing `card_steps`), never a fetch plus CPU copy (item 4).
  - The title's CPU reading: only then is the region fetched and merged, in batches with the others asked in the
    same landing (one list, one fence; never one at a time).
- **CPU writes are not reads.**
  - A full overwrite of a 32-byte run / page by the title (seen by the guard or write watch, sized by the
    instruction's width as `gpu_who::access_size` decodes it) bumps `cpu_version` for the run; the card's old bytes
    there are dead only if no read and no partial write came between (proved by the guard order), else the run is
    treated as partial (item 5).
  - A partial write: the changed runs go up and are merged into the card side on the card (the send path's runs and
    `SCATTER`); the bytes not written stay the card's. No fetch (item 6; today's `merge_under_writes` already does
    this for copies whose reference is current, the change is not to bring a held piece down first).
- **Fences.** A title fence is signalled only when every region a flight wrote that the title may read *through the
  CPU* has its newest bytes reachable by that read: either landed, or guarded so that the read faults and fetches
  before it returns (as the lazy path did, but batched per landing). Regions only the card reads need nothing before
  the signal. Aliasing: versions live on title addresses, not on copies, so every view of the same bytes sees the
  same version; a copy whose bytes another copy wrote is stale until refreshed card to card.
- **Fallback.** Anything not known exactly (a region without watch or guard, a write of unknown size, a copy with no
  card side, a list the analysis did not see) takes today's path: land the whole piece before the fence.

## Inputs from other fronts

- Front 3 (`VICTORY_WRITE_MARKS`, branch `w15/compare`): the bitmap of pieces shaders wrote gives `card_version`
  bumps without the compare pass's hashing, and the set of pieces to look at for landing.
- Front 4 (`VICTORY_SEND_OVERLAP`): the ring and the copy queue are where card-to-card refreshes and batched
  fetches go.

## Diagnostics first (this branch)

- `VICTORY_GPU_RESIDENT=1 VICTORY_GPU_RESIDENT_WHO=1`: who touches what the card wrote, now in bytes per origin and
  class (card-written dwords, same page only, neighbour bytes), bytes fetched for the runtime's own reads, and MB per
  second merged down and written by the card (`host/gpu_who.rs`).
- `VICTORY_ECHO_CENSUS=1`: of the bytes sent up to copies, those on pages landed this frame or the one before
  (bytes that came down and go up again) (`host/send.rs`, `echo_census`).
- `VICTORY_WAIT_BLAME=1`: which CPU step waited for which flight and why it was not done on the card.

## What the census in bytes found (current configuration, diagnostic run)

With `VICTORY_GPU_RESIDENT=1` a demoted piece is never taken again, so the census records who touches each piece
first. Of ~950 first touches about 630 were the runtime's own reads and ~320 the title's, almost all of them
writes; the title's reads of card-written bytes were 22 accesses. The runtime's readers, in order:
`copy_mapped` through `lazy_land::read_beside` (title memory copied into memory of ours: refreshes of CPU sides
and the arenas of `memory.rs`), 21 MB of card-written dwords; `Shadow::merge_under_writes_atomic` (a CPU write
merged into a piece the card holds), 8 MB; `relay_card_back` (`take_owned_over`); `copy_mapped_fill` (fills of
upload memory); `Host::card_before` (`ensure_many`, the send path).

Of the ~20 MB a frame sent up to copies, ~2 MB lie on pages landed this frame or the one before: a card-to-card
refresh between overlapping copies is worth at most that.

The settle that dominates (`VICTORY_WAIT_BLAME`): one fill of 384 bytes of upload memory read inside the heap
declared written as a whole, about once every ten frames, ~67 ms each time, refused by `card_steps` as
`BEHIND_PLACED`. The switches written for that case (`VICTORY_PLACED_READS`, `VICTORY_PLACED_ORDER`) are measured
before anything new is written for it.

## Steps, each behind a switch, each with a differential check

0. Measure `VICTORY_PLACED_READS=1 VICTORY_PLACED_ORDER=1` against the settles above.
1. Ownership per 4 KiB page instead of per 64 KiB block, taken again after the next landing that finds the card
   wrote it (today a demoted block is never taken again); runtime refreshes of a CPU side whose bytes are newest
   on the card skip those bytes instead of fetching (the card side needs nothing from them).

2. Card-side execution of our CPU steps whose source is newest on the card (settles `WHY_READ`).
3. Card-to-card refresh of overlapping copies instead of land-then-send (echo bytes).
4. Writes that do not need the old bytes no longer demote / fetch.
5. Per-page versions with batched fetch on the title's CPU reads only; fences as above.
6. With write marks: no compare pass for unmarked pieces.

Differential mode for each: run the new decision and today's side by side for a submission; compare the title
memory bytes a CPU read would see (fetched for the check) and count mismatches; any mismatch disables the step for
that region and logs it.

## Measures for each step

Frame time, card busy time, preparation time, landing time, settle time, bytes landed, readback copy commands,
bus traffic (up and down), process RAM (working set and commit), VRAM and shared memory, and the picture
(screenshots of the test scene against the reference) and data coherence (mismatches of the differential mode).
