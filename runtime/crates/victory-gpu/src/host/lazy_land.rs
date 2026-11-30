//! Fetch what shaders wrote only when the title can observe it
//! (`VICTORY_LAND_LAZY`, off by default).
//!
//! `VICTORY_LAND_LAZY=dry` changes nothing in the frame: every piece the
//! compare flags is still fetched and merged as before. It counts the pieces
//! the lazy rule would have left in the card's copy instead, so a run can say
//! what the rule is worth. Plain title reads of shader memory are calls of
//! the title and reach no code of ours; a dry count of them is a count of the
//! runtime's own reads of the same bytes, not of the title's.
//!
//! `VICTORY_LAND_LAZY=1` leaves a flagged piece in the card's copy. A piece is
//! fetched with the next landing that carries a fence signal or a
//! bottom-of-pipe write behind the flight that wrote it, after [`KEEP`]
//! landings, or when the held pieces pass [`BYTE_CAP`] bytes. The last two are
//! safety valves: console readback practice tolerates data a frame or two
//! late, but not data that never arrives. A held piece is merged against the
//! send its own flight ran behind, so a title write after that send still
//! wins; notes of those sends are kept until the piece is fetched.
//!
//! `VICTORY_LAND_LAZY=2` is the fault-driven rule. A flagged piece stays in
//! the card's copy and the title's pages that hold it are made `PAGE_NOACCESS`
//! through the guards in [`crate::watch`]. The first title access to one of
//! those pages fetches the piece (waiting for the flight if it has not run),
//! merges it as the ordinary landing does, puts the protection back and
//! resumes the instruction. The runtime's own reads of such a page force the
//! fetch before the copy starts, so no copy can take the older bytes of the
//! card's copy as if they were the title's. A fence signal or a bottom-of-pipe
//! write lands only its own small value: it is not a reason to fetch pieces.
//! Pieces still held after [`frames`] frames, past [`FAULT_BYTE_CAP`] bytes,
//! or whose copy is going away are fetched by the landing thread instead
//! (`VICTORY_LAND_LAZY_FRAMES`, default 8).
//!
//! How a picture could break: the title reads a shader-written byte through a
//! view of the same page that the guards cannot cover, or through code that
//! bypasses the runtime's copies, and no fault reaches this handler. Such a
//! read sees the older bytes in title memory. For that reason pieces of a
//! page shown at more than one view, of a copy with no CPU side, and of a copy
//! placed on the title's own memory are never deferred: they stay eager.
//! Between putting the protection back and merging the fetched bytes there is
//! the same short window that an ordinary landing has; the merge writes whole
//! dwords that differ, so a title write beside them survives.
//!
//! `VICTORY_LAND_HANDOFF=1` (off by default) makes a fault's fetch run on the
//! landing thread, the one that fetches eager pieces in
//! [`crate::host::Host::relay_card_back`]. The faulting thread only queues the
//! piece and waits on a condition: it makes no D3D12 call and holds no lock of
//! ours while it waits. Without the switch the older path stays: the faulting
//! thread records and executes a list of its own, which is wrong when that
//! thread is the submitting thread in the middle of preparing a submission
//! (it waits for a fence only it can signal, while holding the submission's
//! locks).
//!
//! How a picture could break with the hand-off: the faulting thread is held
//! until the landing thread reaches the piece. The landing thread lands
//! flights in order and does not take the submission lock, so it can always
//! get there, but a fetch queued while no flight is in the air waits for the
//! next landing's wake-up instead of running at the fault. The bytes are the
//! same; only the pause is longer.
//!
//! `VICTORY_LAND_LAZY=3` is `=2` plus a coherence directory ([`dir`]): per
//! 64 KiB block of title memory, whether its newest bytes are in title
//! memory or in one copy's card side (the owner of a held piece), byte-exact,
//! and which other copies hold them card side too. The title's heap is seen
//! through many overlapping copies; under `=2` a refresh of copy B over a
//! held piece of copy A fetched the piece to title memory and read it back
//! up (about 390 of 402 fetches a frame, measured). Under `=3`:
//! - a refresh of B leaves the held bytes out of its title read
//!   ([`alias_split`]) and queues a card-to-card copy A -> B; the next
//!   submission records it in a list of its own on the drawing queue, after
//!   the list that sends CPU sides up and before the submission's lists
//!   (`Host::card_before`): queue order, no CPU wait, no fetch. B becomes a
//!   holder. A refresh of A itself, or of a holder, leaves them out too.
//! - a copy that cannot take a card copy (no card side, no CPU side, placed)
//!   fetches as with `=2`, then copies the bytes from title memory.
//! - [`ensure`], [`ensure_many`] and [`held_over`] ask byte-exact, not by
//!   block: the bytes of a guarded block outside the piece are current in
//!   title memory (no other piece may share the block, and the title cannot
//!   write it without a fault).
//! - a copy whose submission compares (declares shader writes or looks at
//!   its ranges) takes no card copy: its pieces are fetched, then its CPU
//!   side copied from title memory, so its two sides agree before the
//!   compare. The same CPU copy is made for every holder once a piece is
//!   fetched (`Host::card_before` takes them from [`take_resync`]).
//! - a runtime read of a guarded block that meets no held byte costs no
//!   fetch, no fault and no asking: the held bytes it does meet are fetched
//!   ([`ensure`]), the others are read at our own, never guarded, view of
//!   the same pages ([`read_beside`]); a plain read at the title's address
//!   would fault on the guard, and the kernel's would read zeros. (Measured
//!   before this: 1,241-1,381 such reads a frame.)
//! - the write watch takes a guarded block for known (nothing can write a
//!   no-access block): askings of ranges with one are answered by the bits,
//!   not refused by the kernel and asked block by block.
//! - a fetch goes on the card's copy queue, beside the drawing queue, when
//!   no submission in the air may write the piece (its own flight has
//!   landed, so there is nothing to wait for); else on the drawing queue as
//!   before.
//! Fetches to title memory remain for title faults, the runtime's CPU
//! readers (texture hashing, safe copies, fills), compares, and the valves.
//!
//! Why card-to-card copies were asked for 0 times a frame (run 543): no
//! copy's refresh met a held byte of another copy (a refresh that does goes
//! through [`alias_split`] and is counted). With the runtime fetches down
//! from about 402 to 12-15 a frame and 1,241-1,381 reads a frame meeting a
//! guarded block but no held byte, the fetches of `=2` were, by these
//! counts, for copies meeting a held piece's 64 KiB block, not its bytes.
//! The path stays for a title whose copies do share held bytes.
//!
//! How a picture could break with `=3`: a holder's CPU side is older than
//! its card side until the piece is fetched. Any reader of that CPU side
//! other than the refresh and the compare (none known) would see older
//! bytes. A copy's hashes of its card side go stale with a card copy; it is
//! marked so and its next compare hashes it whole.
//!
//! Not done here: moving a fill that reads a held page to a card-side copy.
//! The runtime's reader asks for the fetch first instead, which is safe but
//! gives back none of the copying on that reader.

// Lock order (TABLE is a leaf; never carry its guard into these operations):
// Entry                         | Possible caller locks
// title VEH                     | arbitrary title/runtime locks; watch handler
// ensure / safe-copy helpers    | submitted, Deferred; callers must resolve reads
//                               | before QUEUE_ORDER, CARD_WORK, before, merging
// relay merge workers           | before / merging; suppress recursive ensure
// fetch_lazy                    | FETCH -> QUEUE_ORDER; release QUEUE_ORDER before wait;
//                               | watch guards, Shadow::before -> dirty -> sent
// relay_card_back               | CARD_WORK, QUEUE_ORDER, watch guards; merge workers
//                               | take Shadow::merging -> dirty -> sent
// finish / remapped             | TABLE bookkeeping, then watch (never nested)
// handoff notification          | LINE, only after releasing TABLE
// A claim remains in TABLE while its owner works without TABLE. Other askers
// wait on FETCHED, which atomically releases TABLE. Arbitrary VEH entry
// under a fetch lock remains a separate hazard.

// With `=3` ([`alias_split`]): the directory lives in TABLE and is read and
// changed only under it, never with another lock inside. A refresh reads the
// copy's pending ranges before it takes TABLE. Card-to-card copies are
// queued on ALIASES (a leaf) and recorded by `Host::card_before` under its
// own locks; CPU copies of holders ([`take_resync`]) are made there before
// QUEUE_ORDER and CARD_WORK, as a refresh would.

pub(crate) mod dir;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

/// What the environment asked for, read once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Everything as before.
    Off,
    /// Everything as before, plus the dry-run count.
    Dry,
    /// Leave flagged pieces in the card's copy until they are due.
    Lazy,
    /// Leave them until a title fault or a safety valve fetches them.
    Fault,
    /// `Fault`, and a copy that needs bytes newer in another copy's card
    /// side gets them card to card ([`dir`]) instead of by a fetch.
    Alias,
}

impl Mode {
    fn text(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Dry => "dry",
            Self::Lazy => "1",
            Self::Fault => "2",
            Self::Alias => "3",
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var_os("VICTORY_LAND_LAZY").as_deref()))
}

/// The parse used by [`mode`], pure for the tests.
fn parse_mode(v: Option<&std::ffi::OsStr>) -> Mode {
    match v {
        Some(v) if v == "1" => Mode::Lazy,
        Some(v) if v == "2" => Mode::Fault,
        Some(v) if v == "3" => Mode::Alias,
        Some(v) if v == "dry" => Mode::Dry,
        _ => Mode::Off,
    }
}

/// Whether the fault-driven rule is on (`=2`, and `=3` on top of it).
pub(crate) fn fault_on() -> bool {
    matches!(mode(), Mode::Fault | Mode::Alias)
}

/// Whether guarded pieces can be held at all: the fault rule, or the
/// GPU-resident pieces (`VICTORY_GPU_RESIDENT=1`, [`super::gpu_owned`]),
/// which are held pieces of this table too. The guards, the fault, the
/// runtime readers' fetches and the landing thread's valves follow this;
/// which flagged pieces are deferred still follows [`fault_on`]. The same
/// as [`fault_on`] when `VICTORY_GPU_RESIDENT` is off.
pub(crate) fn guards_on() -> bool {
    fault_on() || super::gpu_owned::enabled()
}

/// Whether `=3` is on: the coherence directory ([`dir`]) and card-to-card
/// copies between overlapping copies. See [`alias_split`].
pub(crate) fn alias_on() -> bool {
    mode() == Mode::Alias
}

/// Whether a fault's fetch is handed to the landing thread instead of
/// recording and executing a list on the faulting thread
/// (`VICTORY_LAND_HANDOFF=1`, off by default; read once).
///
/// What it does: a title fault or a runtime read of a held piece queues the
/// piece on the landing thread and waits on [`FETCHED`] for the merge. The
/// landing thread fetches it with the same list, allocator, queue, fence and
/// staging buffer it uses for eager pieces, so no D3D12 call is made from a
/// vectored exception handler or from a thread holding the submission's
/// locks. Without it the old path runs `Host::fetch_lazy` on the caller.
///
/// Locks: a fault taken while the submitting thread holds `Host::submitted`
/// or a list's `Deferred` waits here, but the landing thread takes neither.
/// A read under `Shadow::before`, `Shadow::merging`, `QUEUE_ORDER` or
/// `CARD_WORK` calls [`ensure`] before taking that lock, so no waiter holds
/// what the landing thread needs. The landing thread itself uses the older
/// private-list fetch, since it cannot queue a piece to itself.
///
/// How a picture could break: none from the bytes themselves (the merge is
/// the eager one), but a fault taken at a moment when the landing thread is
/// occupied waits until it is free. If the landing thread were to stop, a
/// faulting thread would wait with it; the safety valves still fetch pieces
/// on the landing thread, and no wait here holds a lock that thread needs.
pub(crate) fn handoff() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_handoff(std::env::var_os("VICTORY_LAND_HANDOFF").as_deref()))
}

/// The parse used by [`handoff`], kept pure for the tests (the switch itself
/// is read once from the environment).
fn parse_handoff(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_some_and(|v| v == "1")
}

/// Landings a piece may be left for, even with no title observation.
pub(crate) const KEEP: u32 = 2;
/// Held bytes that force a fetch, even with no title observation.
pub(crate) const BYTE_CAP: u64 = 16 << 20;

/// Frames a piece may be held with `=2` before the landing thread fetches it
/// (`VICTORY_LAND_LAZY_FRAMES`, default 8; read once). A title that keeps a
/// shader-written buffer for a second is still entitled to the bytes: this is
/// the upper bound on how late a read of a page nobody faults on can be.
pub(crate) fn frames() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_LAND_LAZY_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(8)
            .max(1)
    })
}

/// Held bytes with `=2` that make the landing thread fetch pieces even with no
/// fault. The card's copy of a piece can be read back at any time, but a card
/// with little room cannot keep unbounded old bytes of a copy alive.
pub(crate) const FAULT_BYTE_CAP: u64 = 256 << 20;

/// Why a fetch of held pieces was due.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cause {
    Observation,
    Age,
    Size,
    /// A title read faulted on a guarded page.
    TitleRead,
    /// A title write faulted on a guarded page.
    TitleWrite,
    /// A copy, a fill or another CPU step of the runtime read the page.
    Runtime,
    /// The copy holding the piece is going away.
    Destroy,
}

impl Cause {
    fn stat(self) -> usize {
        match self {
            Self::Observation => 6,
            Self::Age => 7,
            Self::Size => 8,
            Self::TitleRead => 13,
            Self::TitleWrite => 14,
            Self::Runtime => 15,
            Self::Destroy => 16,
        }
    }
}

/// Since the last frame line. Dry: flagged pieces and bytes, and those the
/// lazy rule would have left (all of them: an eager case is a value write,
/// which is not one of these pieces). Lazy: pieces left at completion,
/// fetches by cause, pieces and bytes fetched, observations seen, landings.
/// Fault: also faults by cause, time in them, and the pieces still held;
/// slots 4 and 5 count fetches handed to the landing thread and the time
/// their faulting threads waited. `=3` ([`alias_on`]): 24 card-to-card
/// copies asked by refreshes, 25 their bytes, 26 bytes a refresh left out because the
/// copy's own card side has them already (owner or holder), 27 card copies
/// given up at the submission (fetched and copied from title memory
/// instead), 28 bytes of holders' CPU sides copied from title memory after a
/// fetch, 29 reads of a copy that cannot take a card copy (fetched), 30
/// runtime reads that touched a held block but no held byte (no fetch), 31
/// blocks the directory holds as newer in a card side (set), 32 runtime
/// reads of a guarded block's other bytes made at our own view of its pages
/// ([`read_beside`]) and 33 their bytes, 34 such reads with no view to read
/// at (the pieces were fetched by block), 35 fetches made on the copy queue
/// and 36 on the drawing queue (`Host::fetch_lazy_batch`).
pub(crate) static STATS: [AtomicU64; 40] = [const { AtomicU64::new(0) }; 40];

/// Faults and time are counted where they happen, which may be a title thread
/// with no frame line in sight.
pub(crate) fn add(which: usize, n: u64) {
    STATS[which].fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn set(which: usize, n: u64) {
    STATS[which].store(n, Ordering::Relaxed);
}

/// The last D3D12 call made by a fetch of a held piece. Set just before each
/// call, so a device removal can say which one failed instead of hiding it
/// behind a completed fence value of `u64::MAX`.
static LAST_FETCH_CALL: Mutex<&'static str> = Mutex::new("none");

/// Notes the D3D12 call a fetch is about to make.
pub(crate) fn note_fetch_call(call: &'static str) {
    *LAST_FETCH_CALL.lock().unwrap_or_else(|e| e.into_inner()) = call;
}

/// The last D3D12 call a fetch made, for the device-removal log.
pub(crate) fn last_fetch_call() -> &'static str {
    *LAST_FETCH_CALL.lock().unwrap_or_else(|e| e.into_inner())
}

/// One piece left in a card copy, waiting for an access to its title pages.
#[derive(Clone)]
pub(crate) struct Piece {
    pub(crate) shadow: Arc<crate::shadow::Shadow>,
    /// Offsets in the copy.
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    /// The fence of the flight whose compare flagged this piece; a fetch
    /// waits for it and the merge uses it to keep later title writes.
    pub(crate) fence: u64,
    /// Title address of the first byte, for the fault lookup.
    pub(crate) title: usize,
    /// Frame at which the piece was left.
    pub(crate) since: u64,
    /// Set when the copy holding it is dropped.
    pub(crate) destroyed: bool,
    /// Set while a fetch owns the piece. A fault that arrives then waits for
    /// the fetch to finish instead of starting a second merge.
    pub(crate) claimed: bool,
    /// A whole block owned by the card (`VICTORY_GPU_RESIDENT=1`,
    /// [`super::gpu_owned`]): no age or size valve gives it back, and its
    /// fetch demotes it for good.
    pub(crate) owned: bool,
}

impl Piece {
    fn bytes(&self) -> u64 {
        (self.hi - self.lo) as u64
    }
}

/// The pieces still held. Pure apart from the table's own bookkeeping; the
/// table is the only writer and its mutex protects only this bookkeeping.
#[derive(Default)]
pub(crate) struct Table {
    pieces: Vec<Piece>,
    /// Fault fetches handed to the landing thread, in the order asked. They
    /// are already claimed; [`take_requests`] gives them to that thread and
    /// [`finish`] takes them out again when the merge is done.
    requests: Vec<(Cause, Piece)>,
    /// `=3`: where each block's newest bytes are. Kept for every level (it
    /// is the pieces' blocks again); asked only with [`alias_on`].
    dir: dir::Directory,
    /// The copies named as holders in `dir`, by id.
    holders: Vec<(u64, Weak<crate::shadow::Shadow>)>,
    /// Holders' title ranges whose CPU side is older than their card side,
    /// now that the piece is in title memory ([`take_resync`]).
    resync: Vec<(Weak<crate::shadow::Shadow>, usize, usize)>,
}

impl Table {
    /// Held pieces and bytes, as the frame line reports them.
    pub(crate) fn size(&self) -> (u64, u64) {
        (self.pieces.len() as u64, self.pieces.iter().map(Piece::bytes).sum())
    }

    /// Whether a piece is waiting for the landing thread. Pure, for tests.
    #[cfg(test)]
    fn requested(&self, piece: &Piece) -> bool {
        self.requests.iter().any(|(_, p)| Self::same(p, piece))
    }

    fn insert(&mut self, piece: Piece) {
        self.dir.card_newest(piece.shadow.id(), piece.title, piece.hi - piece.lo, piece.fence);
        set(31, self.dir.counts().0 as u64);
        GUARDED.add(piece.title, piece.hi - piece.lo);
        self.pieces.push(piece);
    }

    /// The held piece of the copy `owner` that holds title byte `at`.
    fn piece_of(&self, owner: u64, at: usize) -> Option<&Piece> {
        self.pieces.iter().find(|p| p.shadow.id() == owner && p.title <= at && at < p.title + (p.hi - p.lo))
    }

    /// `=3`: the first held piece with a byte in `[at, at + len)`.
    fn first_newer(&self, at: usize, len: usize) -> Option<Piece> {
        let n = *self.dir.newer_in(u64::MAX, at, len).first()?;
        self.piece_of(n.owner, n.lo).cloned()
    }

    /// `=3`: the held pieces with a byte in any of `ranges`.
    fn newer_any(&self, ranges: &[(usize, usize)]) -> Vec<Piece> {
        let mut out: Vec<Piece> = Vec::new();
        for &(at, len) in ranges {
            for n in self.dir.newer_in(u64::MAX, at, len) {
                let mut x = n.lo;
                while x < n.hi {
                    let Some(p) = self.piece_of(n.owner, x) else { break };
                    if !out.iter().any(|q| Self::same(q, p)) {
                        out.push(p.clone());
                    }
                    x = p.title + (p.hi - p.lo);
                }
            }
        }
        out
    }

    /// The overlap test the level asks for: byte-exact with `=3`, by
    /// guarded block below it.
    fn held_in(&self, at: usize, len: usize) -> Option<Piece> {
        if alias_on() {
            let found = self.first_newer(at, len);
            if found.is_none() && self.overlaps(at, len) {
                add(30, 1);
            }
            found
        } else {
            self.first_overlapping(at, len)
        }
    }

    fn note_holder(&mut self, id: u64, shadow: &Arc<crate::shadow::Shadow>) {
        if !self.holders.iter().any(|(h, _)| *h == id) {
            self.holders.push((id, Arc::downgrade(shadow)));
        }
    }

    /// A piece's bytes are in title memory again: its blocks leave the
    /// directory and its holders are due a CPU copy (`resync`), unless the
    /// memory itself is gone.
    fn title_newest(&mut self, piece: &Piece, resync: bool) {
        let holders = self.dir.title_newest(piece.shadow.id(), piece.title, piece.hi - piece.lo);
        if resync {
            for h in holders {
                if let Some((_, weak)) = self.holders.iter().find(|(id, _)| *id == h.id) {
                    self.resync.push((weak.clone(), h.lo, h.hi));
                }
            }
        }
        let (_, held) = self.dir.counts();
        if held == 0 {
            self.holders.clear();
        }
        set(31, self.dir.counts().0 as u64);
    }

    fn same(a: &Piece, b: &Piece) -> bool {
        Arc::ptr_eq(&a.shadow, &b.shadow) && a.lo == b.lo && a.hi == b.hi
    }

    /// The blocks a piece has guarded. A guard is a whole 64 KiB block, so a
    /// fault anywhere in one is a fault for the piece whose bytes it holds.
    fn blocks(piece: &Piece) -> std::ops::Range<usize> {
        piece.title / crate::watch::BLOCK..piece.title.saturating_add(piece.hi - piece.lo).div_ceil(crate::watch::BLOCK)
    }

    #[cfg(test)]
    fn first_covering(&self, at: usize) -> Option<&Piece> {
        self.pieces.iter().find(|p| (p.title..p.title + (p.hi - p.lo)).contains(&at))
    }

    /// The piece whose guarded block holds `at`. The title can touch any byte
    /// of a page, not only the bytes a piece occupies in it.
    fn first_covering_block(&self, at: usize) -> Option<Piece> {
        let block = at / crate::watch::BLOCK;
        self.pieces.iter().find(|p| Self::blocks(p).contains(&block)).cloned()
    }

    /// The first held piece whose guarded blocks a range touches.
    fn first_overlapping(&self, at: usize, len: usize) -> Option<Piece> {
        if len == 0 {
            return None;
        }
        let (first, last) = (at / crate::watch::BLOCK, at.saturating_add(len - 1) / crate::watch::BLOCK);
        self.pieces.iter().find(|p| {
            let blocks = Self::blocks(p);
            blocks.start <= last && first < blocks.end
        }).cloned()
    }

    /// Whether a range touches any guarded block of a held piece.
    pub(crate) fn overlaps(&self, at: usize, len: usize) -> bool {
        self.first_overlapping(at, len).is_some()
    }

    /// Whether a new piece can guard its blocks without sharing one with an
    /// older piece: one guard can bring down only one piece.
    fn shares_blocks(&self, at: usize, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let (first, last) = (at / crate::watch::BLOCK, at.saturating_add(len - 1) / crate::watch::BLOCK);
        self.pieces.iter().any(|p| {
            let blocks = Self::blocks(p);
            blocks.start <= last && first < blocks.end
        })
    }

    fn claim(&mut self, piece: &Piece) -> bool {
        if let Some(held) = self.pieces.iter_mut().find(|p| Self::same(p, piece)) {
            held.claimed = true;
            true
        } else {
            false
        }
    }

    fn unclaim(&mut self, piece: &Piece) {
        if let Some(held) = self.pieces.iter_mut().find(|p| Self::same(p, piece)) {
            held.claimed = false;
        }
    }

    fn claimed(&self, piece: &Piece) -> bool {
        self.pieces.iter().find(|p| Self::same(p, piece)).is_some_and(|p| p.claimed)
    }

    /// Pieces whose safety valve has gone: destroyed first, then age, then
    /// size. Nothing is removed: the fetch has to finish and put the title's
    /// protection back first ([`finish`]).
    pub(crate) fn due(&self, frame: u64, keep: u32, cap: u64) -> Vec<(Cause, Piece)> {
        let mut taken = Vec::new();
        let mut bytes: u64 = self.pieces.iter().filter(|p| !p.owned).map(Piece::bytes).sum();
        for p in &self.pieces {
            if p.claimed {
                continue;
            }
            if p.destroyed {
                taken.push((Cause::Destroy, p.clone()));
            } else if p.owned {
                // The card's for good until a CPU access: no valve.
            } else if frame.saturating_sub(p.since) >= u64::from(keep) {
                taken.push((Cause::Age, p.clone()));
            }
        }
        if bytes >= cap {
            for p in &self.pieces {
                if !p.claimed && !p.owned && !taken.iter().any(|(_, q)| Self::same(q, p)) {
                    taken.push((Cause::Size, p.clone()));
                    bytes = bytes.saturating_sub(p.bytes());
                    if bytes < cap {
                        break;
                    }
                }
            }
        }
        taken
    }

    fn remove(&mut self, piece: &Piece) {
        if self.pieces.iter().any(|p| Self::same(p, piece)) {
            self.title_newest(piece, true);
            // An owned piece's bytes are in title memory: demoted for good.
            super::gpu_owned::fetched(piece);
        }
        let before = self.pieces.len();
        self.pieces.retain(|p| !(Arc::ptr_eq(&p.shadow, &piece.shadow) && p.lo == piece.lo && p.hi == piece.hi));
        if self.pieces.len() < before {
            GUARDED.sub(piece.title, piece.hi - piece.lo);
        }
    }
}

/// Bookkeeping only. Claims serialize fetches; TABLE never protects GPU
/// work, protection changes, or merges. A waiter releases it through FETCHED.
static TABLE: Mutex<Table> = Mutex::new(Table {
    pieces: Vec::new(),
    requests: Vec::new(),
    dir: dir::Directory::new(crate::watch::BLOCK),
    holders: Vec::new(),
    resync: Vec::new(),
});
static FETCHED: Condvar = Condvar::new();
// Fast rejection for the startup/no-piece case: do not enter TABLE from
// arbitrary runtime reads unless there is actually something to fetch.
static HELD: AtomicU64 = AtomicU64::new(0);
/// Blocks guarded by held pieces, for the lock-free look before TABLE
/// (every runtime read, refresh and compare asks it first).
static GUARDED: dir::Guarded = dir::Guarded::new();
static WAITING: AtomicU64 = AtomicU64::new(0);
static LONGEST_WAIT_US: AtomicU64 = AtomicU64::new(0);

struct Asker(std::time::Instant);
impl Asker {
    fn new() -> Self {
        WAITING.fetch_add(1, Ordering::Relaxed);
        Self(std::time::Instant::now())
    }
}
impl Drop for Asker {
    fn drop(&mut self) {
        LONGEST_WAIT_US.fetch_max(self.0.elapsed().as_micros() as u64, Ordering::Relaxed);
        WAITING.fetch_sub(1, Ordering::Relaxed);
    }
}

thread_local! {
    /// Our own reads while merging a piece must not ask for another fetch of it.
    static MERGING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The landing thread must never queue a fetch to itself. A fault or a
    /// runtime read on that thread fetches with the older, private list
    /// instead; it holds none of the submission's locks there.
    static LANDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this piece can be left in the card's copy with a guard on its title
/// pages. A page shown at several views cannot be guarded at all of them, a
/// copy with no CPU side cannot merge what comes back, and a copy placed on
/// the title's own memory has no fetch to make. Those stay eager.
pub(crate) fn can_defer(shadow: &crate::shadow::Shadow, lo: usize, hi: usize) -> bool {
    let start = shadow.span().0 as usize + lo;
    shadow.carded()
        && !shadow.cpu_less()
        && !shadow.is_placed()
        && hi > lo
        && crate::inplace::pages_of(start).len() <= 1
}

/// Leaves a piece in the card's copy and guards its title pages. False if the
/// guard could not be installed, or another piece already guards one of the
/// same blocks: the caller fetches the piece now instead.
pub(crate) fn defer(piece: Piece) -> bool {
    if !guards_on() {
        return false;
    }
    crate::watch::install();
    defer_why(piece, false, false).is_ok()
}

/// Why [`defer_why`] did not hold a piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeferRefused {
    /// Another held piece guards one of its blocks.
    Shares,
    /// The guard could not be made.
    Guard(crate::watch::GuardRefused),
}

/// [`defer`], with the reason when the piece is not held. `take_guarded`
/// and `any_guarded`: see [`crate::watch::lazy_guard_why`]. The caller has
/// checked the switch and installed the handler.
pub(crate) fn defer_why(piece: Piece, take_guarded: bool, any_guarded: bool) -> Result<(), DeferRefused> {
    let (at, len) = (piece.title, piece.hi - piece.lo);
    {
        let table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        if table.shares_blocks(at, len) {
            return Err(DeferRefused::Shares);
        }
    }
    crate::watch::lazy_guard_why(at, len, take_guarded, any_guarded).map_err(DeferRefused::Guard)?;
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    if table.shares_blocks(at, len) {
        drop(table);
        crate::watch::lazy_release(at, len);
        return Err(DeferRefused::Shares);
    }
    table.insert(piece);
    let (n, bytes) = table.size();
    HELD.store(n, Ordering::Release);
    set(20, n);
    set(21, bytes);
    drop(table);
    add(0, 1);
    add(1, 0); // bytes deferred are counted by `flagged` already
    Ok(())
}

/// Puts a fetched piece's pages back before the bytes are merged. The piece
/// stays claimed in the table, so the runtime's readers still wait for
/// [`finish`] instead of copying bytes from the card's older copy.
pub(crate) fn unguard(piece: &Piece) {
    crate::watch::lazy_release(piece.title, piece.hi - piece.lo);
}

/// Finishes a fetch: the piece leaves the table and its pages lose the guard.
///
/// Protection changes run outside TABLE. The claim stays visible until the
/// merge and protection changes finish, then waiters are notified.
pub(crate) fn finish(piece: &Piece) {
    // Keep the claim visible until protection is restored. The caller keeps
    // a Piece alive, so removing the table entry cannot drop its Shadow here.
    crate::watch::lazy_release(piece.title, piece.hi - piece.lo);
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    table.remove(piece);
    table.requests.retain(|(_, p)| !Table::same(p, piece));
    let (n, bytes) = table.size();
    HELD.store(n, Ordering::Release);
    set(20, n);
    set(21, bytes);
    drop(table);
    super::gpu_owned::release_aliases();
    FETCHED.notify_all();
}

/// Pieces a fault or a runtime read handed to the landing thread. The caller
/// has claimed them already; they stay claimed until [`finish`] says the
/// merge is done, so another fault waits on [`FETCHED`] instead of starting a
/// second fetch.
pub(crate) fn take_requests() -> Vec<(Cause, Piece)> {
    if !guards_on() || !handoff() {
        return Vec::new();
    }
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    std::mem::take(&mut table.requests)
}

/// Gives up hand-offs the landing thread cannot fetch (no list, buffer or
/// device). They are unclaimed so a later fault can try again; the guards
/// stay until then, and no waiter is held on a vanished fetch.
pub(crate) fn fail_requests(reason: &'static str) {
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    for (_, piece) in std::mem::take(&mut table.requests) {
        table.unclaim(&piece);
        super::gpu_owned::failed(&piece);
    }
    let (n, bytes) = table.size();
    HELD.store(n, Ordering::Release);
    set(20, n);
    set(21, bytes);
    drop(table);
    FETCHED.notify_all();
    tracing::warn!(reason, "a handed-off piece could not be fetched (VICTORY_LAND_HANDOFF=1)");
}

/// A title fault at `at` (`write`: a store) on a guarded page, by the
/// instruction at `rip`. Fetches the piece and reports whether the fault was
/// ours to take. `us` is the handler's own time, counted apart from the
/// fetch and merge. A fault on another view of an owned block
/// (`VICTORY_GPU_RESIDENT_WHO`) fetches the block's piece.
pub(crate) fn fault(at: usize, write: bool, us: u64, rip: usize) -> bool {
    if !guards_on() {
        return false;
    }
    let owned = super::gpu_owned::fault(at, write);
    crate::access::census::fault(at, write);
    let who = owned && super::gpu_who::on();
    let code = if who { super::gpu_who::code_at(rip) } else { Vec::new() };
    add(17, 1);
    add(18, us);
    let cause = if write { Cause::TitleWrite } else { Cause::TitleRead };
    let primary = super::gpu_owned::alias_primary(at);
    let done = match primary {
        Some(p) => fetch_at(p, cause) || fetch_at(at, cause),
        None => fetch_at(at, cause),
    };
    if who {
        super::gpu_who::title_fault(rip, &code, primary.unwrap_or(at), write);
    }
    done
}

/// A runtime read of title memory. Nothing may copy a stale piece into a host
/// buffer: fetch it first, through the same path a fault uses.
#[track_caller]
pub(crate) fn ensure(at: usize, len: usize) {
    ensure_by(at, len, alias_on(), std::panic::Location::caller());
}

/// [`ensure`], byte-exact (`exact`, the rule of `=3`) or by guarded block.
/// `caller`: who asked (`VICTORY_GPU_RESIDENT_WHO`).
fn ensure_by(at: usize, len: usize, exact: bool, caller: &'static std::panic::Location<'static>) {
    if !guards_on() || len == 0 || MERGING.with(|m| m.get()) || HELD.load(Ordering::Acquire) == 0 {
        return;
    }
    // Other views of owned blocks (`VICTORY_GPU_RESIDENT_WHO`): their
    // blocks' pieces, at the addresses the table knows them by.
    if super::gpu_owned::aliases_any() && !NO_FETCH.with(|c| c.get()) {
        for (a, n) in super::gpu_owned::alias_ranges(at, len) {
            ensure_by(a, n, false, caller);
        }
    }
    if !GUARDED.maybe(at, len) {
        return;
    }
    // A reader under a copy's lock that fetches here would wait for a
    // fetch that waits for that lock (run 472): such a reader asks
    // [`held_over`] instead and leaves the page for later ([`NoFetch`]).
    if NO_FETCH.with(|c| c.get()) {
        return;
    }
    loop {
        let piece = {
            let table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
            if exact { table.held_in(at, len) } else { table.first_overlapping(at, len) }
        };
        let Some(piece) = piece else {
            return;
        };
        // A failed fetch leaves the guard and the piece for another try, but
        // this read goes on rather than spin on a device that cannot copy.
        if !fetch_one(&piece, Cause::Runtime) {
            return;
        }
        if piece.owned && super::gpu_who::on() {
            super::gpu_who::runtime(caller, at, len, (piece.title, piece.title + (piece.hi - piece.lo)));
        }
    }
}

fn fetch_at(at: usize, cause: Cause) -> bool {
    let piece = TABLE.lock().unwrap_or_else(|e| e.into_inner()).first_covering_block(at);
    let Some(piece) = piece else {
        return false;
    };
    fetch_one(&piece, cause)
}

/// The thread-local set while a merge is reading title memory through the
/// runtime's own helpers. Those reads must not ask for another fetch of the
/// piece being merged.
pub(crate) struct Merging(bool);

impl Merging {
    /// Marks this thread as merging. Drop the guard to mark it done.
    pub(crate) fn new() -> Self {
        Merging(MERGING.with(|m| m.replace(true)))
    }
}

impl Drop for Merging {
    fn drop(&mut self) {
        MERGING.with(|m| m.set(self.0));
    }
}

/// Marks the thread that lands flights. [`fetch_one`] keeps its hand-off off
/// here: this thread is the one that would have to pick the piece up, so it
/// fetches with its own list rather than waiting for itself.
pub(crate) struct Landing;

impl Landing {
    pub(crate) fn new() -> Self {
        LANDING.with(|l| l.set(true));
        Landing
    }
}

impl Drop for Landing {
    fn drop(&mut self) {
        LANDING.with(|l| l.set(false));
    }
}

/// Runs one fetch. With [`handoff`] the piece is only queued for the landing
/// thread and this thread waits on [`FETCHED`]; without it the older path
/// calls `Host::fetch_lazy` here. A piece already claimed by the landing
/// thread is waited for on the same condition in both paths.
fn fetch_one(piece: &Piece, cause: Cause) -> bool {
    let _asker = Asker::new();
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if !table.pieces.iter().any(|p| Table::same(p, piece)) {
            return true;
        }
        if !table.claimed(piece) {
            break;
        }
        table = FETCHED.wait(table).unwrap_or_else(|e| e.into_inner());
    }
    let started = std::time::Instant::now();
    table.claim(piece);
    super::gpu_owned::begin(piece, cause == Cause::Runtime);
    if handoff() && crate::host::relay() && !LANDING.with(|l| l.get()) {
        // No D3D12 call, and no lock of ours, on the faulting thread. The
        // landing thread never takes the submission lock; see the lock-order
        // note on `handoff`. Drop the table before poking its line, or the
        // two threads would take the locks in opposite orders.
        table.requests.push((cause, piece.clone()));
        add(4, 1);
        drop(table);
        crate::host::relay_poke_handoff();
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        while table.pieces.iter().any(|p| Table::same(p, piece)) {
            table = FETCHED.wait(table).unwrap_or_else(|e| e.into_inner());
        }
        drop(table);
        super::gpu_owned::release_aliases();
        add(cause.stat(), 1);
        add(5, started.elapsed().as_micros() as u64);
        add(19, started.elapsed().as_micros() as u64);
        return true;
    }
    // A claim is the ownership token, not the mutex. Never hold TABLE
    // across the fetch's queue lock, GPU wait, watch lock or merge locks.
    drop(table);
    let _merging = Merging::new();
    let done = crate::host::host().is_some_and(|host| host.fetch_lazy(piece));
    drop(_merging);
    add(cause.stat(), 1);
    add(19, started.elapsed().as_micros() as u64);
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    if done {
        // The fetch restored protection and merged before publishing completion.
        table.remove(piece);
        table.requests.retain(|(_, p)| !Table::same(p, piece));
        let (n, bytes) = table.size();
        HELD.store(n, Ordering::Release);
        set(20, n);
        set(21, bytes);
    } else {
        table.unclaim(piece);
        super::gpu_owned::failed(piece);
    }
    drop(table);
    super::gpu_owned::release_aliases();
    if !done {
        tracing::warn!("a guarded piece could not be fetched (VICTORY_LAND_LAZY=2)");
    }
    FETCHED.notify_all();
    done
}

/// Pieces whose safety valve has gone, for the landing thread to fetch. The
/// pieces stay in the table, claimed, until [`finish`] says the fetch is done.
pub(crate) fn take_due(frame: u64) -> Vec<(Cause, Piece)> {
    if !guards_on() {
        return Vec::new();
    }
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let due = table.due(frame, frames(), FAULT_BYTE_CAP);
    for (_, piece) in &due {
        table.claim(piece);
        super::gpu_owned::begin(piece, false);
    }
    due
}

/// `VICTORY_GPU_RESIDENT`: the owned pieces whose blocks any of `ranges`
/// (title address, bytes) touches and that no fetch has claimed, claimed
/// for the landing thread, which fetches and merges them with its own
/// pieces and [`finish`]es them, as it does the pieces of [`take_due`].
/// Pieces another fetch has claimed already are left to it.
#[track_caller]
pub(crate) fn take_owned_over(ranges: &[(usize, usize)]) -> Vec<(Cause, Piece)> {
    if ranges.is_empty() || HELD.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let found: Vec<Piece> = table.overlapping_any(ranges).into_iter().filter(|p| p.owned && !p.claimed).collect();
    for p in &found {
        table.claim(p);
        super::gpu_owned::begin(p, true);
    }
    drop(table);
    if super::gpu_who::on() {
        for p in &found {
            let piece = (p.title, p.title + (p.hi - p.lo));
            super::gpu_who::runtime(std::panic::Location::caller(), piece.0, piece.1 - piece.0, piece);
        }
    }
    found.into_iter().map(|p| (Cause::Runtime, p)).collect()
}

/// A copy holding pieces is going away. The pieces are fetched by the landing
/// thread before the buffer can be reused.
pub(crate) fn gone(id: u64) {
    if !guards_on() {
        return;
    }
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    for p in &mut table.pieces {
        if p.shadow.id() == id {
            p.destroyed = true;
        }
    }
}

/// Title memory was remapped, unmapped or freed: no guard may be left on a
/// page that is no longer the one the piece described.
pub(crate) fn remapped(at: usize, len: usize) {
    if !guards_on() {
        return;
    }
    // Owned blocks there are forgotten, not demoted: the memory is new.
    super::gpu_owned::forget(at, len);
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<Piece> = table
        .pieces
        .iter()
        .filter(|p| at < p.title + (p.hi - p.lo) && p.title < at.saturating_add(len))
        .cloned()
        .collect();
    for p in &gone {
        table.title_newest(p, false);
        table.remove(p);
        table.requests.retain(|(_, q)| !Table::same(q, p));
    }
    let (n, bytes) = table.size();
    HELD.store(n, Ordering::Release);
    set(20, n);
    set(21, bytes);
    drop(table);
    for p in &gone {
        crate::watch::lazy_release(p.title, p.hi - p.lo);
    }
    FETCHED.notify_all();
}

// -- the dry run's two extra counts -------------------------------------------------

/// Flagged pieces of the current landing, in title addresses, for the dry
/// count. No protection is installed in `dry`.
static DRY: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn dry_hits(at: usize, len: usize) -> bool {
    len != 0
        && DRY.lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(from, to)| at < to && from < at.saturating_add(len))
}

/// A flagged piece, counted for the dry run.
pub(crate) fn dry_piece(piece: &Piece) {
    DRY.lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((piece.title, piece.title + (piece.hi - piece.lo)));
}

/// A landing ended: what the next landing's watch answers and reads are
/// compared against.
pub(crate) fn dry_landing() {
    DRY.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// The write watch answered for pages that include a flagged piece. It is the
/// closest a dry run can come to asking whether the title wrote the piece
/// before the next flight wrote it again: the watch's answer is taken at the
/// next refresh of that page, not at the write itself.
pub(crate) fn dry_written(at: usize, len: usize) {
    if mode() == Mode::Dry && dry_hits(at, len) {
        add(22, 1);
    }
}

/// A CPU step of the runtime read pages that include a flagged piece.
pub(crate) fn dry_read(at: usize, len: usize) {
    if mode() == Mode::Dry && dry_hits(at, len) {
        add(23, 1);
    }
}

// -- the earlier, protection-free rule ---------------------------------------------

/// Whether the held pieces are fetched in this landing. `observation` says a
/// fence or a bottom-of-pipe write follows the flight in this landing; the
/// title can read shader memory at that point. `age` is the number of
/// landings the oldest held piece has waited. Pure, for the tests.
pub(crate) fn due(observation: bool, age: u32, bytes: u64) -> bool {
    observation || age >= KEEP || bytes >= BYTE_CAP
}

fn cause(observation: bool, age: u32, bytes: u64) -> Option<Cause> {
    if !due(observation, age, bytes) {
        return None;
    }
    if observation {
        Some(Cause::Observation)
    } else if age >= KEEP {
        Some(Cause::Age)
    } else {
        Some(Cause::Size)
    }
}

/// A piece left in a card copy by the protection-free rule.
pub(crate) struct Pending {
    pub(crate) shadow: Arc<crate::shadow::Shadow>,
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    pub(crate) behind: u64,
    pub(crate) landing: u64,
}

/// The oldest send a held piece still has to be compared against. The
/// submission thread reads this before it drops notes of sends; the relay
/// thread owns `Pending` and writes it.
static OLDEST: AtomicU64 = AtomicU64::new(u64::MAX);

fn note_oldest(pending: &[Pending]) {
    let oldest = pending.iter().map(|p| p.behind).min().unwrap_or(u64::MAX);
    OLDEST.store(oldest, Ordering::Release);
}

/// The oldest held piece's send, if any piece is waiting to be fetched.
pub(crate) fn oldest() -> Option<u64> {
    let oldest = OLDEST.load(Ordering::Acquire);
    (oldest != u64::MAX).then_some(oldest)
}

/// The fence of the oldest piece still behind a guard in `=2`. Notes of
/// sends cannot go past it while that piece may still be fetched.
///
/// An owned piece (`VICTORY_GPU_RESIDENT`) is left out: it is merged
/// against no send at all (its fence is `u64::MAX`, see
/// [`super::gpu_owned`]), and it may be held for the whole run, which would
/// keep every note of every send from then on (run 599: the refreshes
/// doubled, 53 to 95-123 ms a frame, as the notes grew).
pub(crate) fn held_oldest() -> Option<u64> {
    if !guards_on() {
        return None;
    }
    TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pieces
        .iter()
        .filter(|p| !p.owned)
        .map(|p| p.fence)
        .min()
}

/// What this landing's compare flagged, whether or not it was deferred.
pub(crate) fn flagged(pieces: u64, bytes: u64) {
    add(2, pieces);
    add(3, bytes);
}

/// Leaves a flagged piece in the card's copy (`=1`).
pub(crate) fn defer_old(pending: &mut Vec<Pending>, piece: Pending) {
    add(0, 1);
    add(1, (piece.hi - piece.lo) as u64);
    pending.push(piece);
    note_oldest(pending);
}

/// Takes the held pieces that are due in this landing. The caller fetches
/// them with the landing's own pieces; the merge must use each piece's own
/// `behind`, not the later send of the new fetch.
pub(crate) fn take_due_old(pending: &mut Vec<Pending>, landing: u64, observation: bool) -> Vec<Pending> {
    if pending.is_empty() {
        return Vec::new();
    }
    let age = pending
        .iter()
        .map(|p| landing.saturating_sub(p.landing))
        .max()
        .unwrap_or(0)
        .min(u32::MAX as u64) as u32;
    let bytes: u64 = pending.iter().map(|p| (p.hi - p.lo) as u64).sum();
    if let Some(why) = cause(observation, age, bytes) {
        add(why.stat(), 1);
        add(9, pending.len() as u64);
        add(10, bytes);
        let taken = std::mem::take(pending);
        note_oldest(pending);
        return taken;
    }
    Vec::new()
}

/// A signal or a bottom-of-pipe write behind the flights in this landing.
pub(crate) fn observation() {
    add(11, 1);
}

/// One more landing with flights, for the line's rate.
pub(crate) fn landing() {
    add(12, 1);
}

/// The frame line for switch users: what was deferred, what was fetched.
pub(crate) fn log(frames: f64) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|v| v.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if s.iter().all(|&v| v == 0.0)
        && WAITING.load(Ordering::Relaxed) == 0
        && LONGEST_WAIT_US.load(Ordering::Relaxed) == 0
    {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    let unseen = if fault_on() {
        ""
    } else {
        "; title reads and title-write faults count 0 (neither is visible here)"
    };
    tracing::info!(
        "lazy landing per frame (VICTORY_LAND_LAZY={}): compare flagged {:.0} pieces {:.1} MB for fetch, the lazy rule left \
         {:.0} pieces {:.1} MB in the card's copies; {:.0} pieces {:.1} MB fetched later, {:.0} by a fence or bottom-of-pipe \
         write, {:.0} by age, {:.0} by size; title-visible points behind landings {:.0}, landings with flights {:.0}{}",
        mode.text(),
        s[2],
        mb(s[3]),
        s[0],
        mb(s[1]),
        s[9],
        mb(s[10]),
        s[6],
        s[7],
        s[8],
        s[11],
        s[12],
        unseen,
    );
    if alias_on() {
        log_alias(&s);
    }
    if fault_on() {
        tracing::info!(
            longest_asker_wait_ms = LONGEST_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 1000.0,
            askers_waiting_now = WAITING.load(Ordering::Relaxed),
            "lazy landing asker waits (maximum since previous frame report)"
        );
        tracing::info!(
            "lazy landing by fault per frame (VICTORY_LAND_LAZY=2, VICTORY_LAND_HANDOFF={}): held {:.0} pieces {:.1} MB; \
             fetched by a title read {:.0}, a title write {:.0}, a runtime step {:.0}, age {:.0}, size {:.0}, a copy going \
             away {:.0}; faults {:.0}, {:.1} ms handling faults and {:.1} ms fetching and merging; handed to the landing \
             thread {:.0} waits {:.1} ms; fetched together (VICTORY_LAND_BATCH) {:.0} times, {:.0} pieces",
            if handoff() { "1" } else { "0" },
            s[20],
            mb(s[21]),
            s[13],
            s[14],
            s[15],
            s[7],
            s[8],
            s[16],
            s[13] + s[14],
            s[18] / 1000.0,
            s[19] / 1000.0,
            s[4],
            s[5] / 1000.0,
            s[22],
            s[23],
        );
    } else if mode == Mode::Dry {
        tracing::info!(
            "lazy landing dry count per frame: flagged pages the title's write was seen on {:.0}, flagged pages a runtime \
             step read {:.0}",
            s[22],
            s[23],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{BYTE_CAP, FAULT_BYTE_CAP, KEEP, Cause, Mode, Table, due, parse_handoff};
    use crate::shadow::Shadow;

    fn piece(at: usize, len: usize, since: u64) -> super::Piece {
        // The table's pure work needs no card: an unbacked copy with a card
        // side is enough to name a piece.
        let shadow = Shadow::unbacked(at as u64, std::ptr::null_mut(), len as u64, true);
        super::Piece { shadow, lo: 0, hi: len, fence: 1, title: at, since, destroyed: false, claimed: false, owned: false }
    }

    #[test]
    fn unobserved_pieces_wait_two_landings() {
        assert!(!due(false, 0, 1));
        assert!(!due(false, KEEP - 1, 1));
        assert!(due(false, KEEP, 1));
    }

    #[test]
    fn an_observation_or_a_large_table_fetches_at_once() {
        assert!(due(true, 0, 1));
        assert!(!due(false, 0, BYTE_CAP - 1));
        assert!(due(false, 0, BYTE_CAP));
    }

    #[test]
    fn mode_is_off_unless_one_two_or_dry_is_asked_for() {
        // The mode is read once from the environment; check the mapping a
        // caller uses, not the process's own environment.
        let parse = |v: Option<&str>| super::parse_mode(v.map(std::ffi::OsStr::new));
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("yes")), Mode::Off);
        assert_eq!(parse(Some("dry")), Mode::Dry);
        assert_eq!(parse(Some("1")), Mode::Lazy);
        assert_eq!(parse(Some("2")), Mode::Fault);
        assert_eq!(parse(Some("3")), Mode::Alias);
        assert_eq!(parse(Some("4")), Mode::Off);
    }

    #[test]
    fn the_table_finds_a_piece_by_any_of_its_title_bytes() {
        let mut table = Table::default();
        table.insert(piece(0x1_0000, 0x4000, 0));
        assert!(table.first_covering(0x1_0000).is_some());
        assert!(table.first_covering(0x1_3fff).is_some());
        assert!(table.first_covering(0x1_4000).is_none());
        assert!(table.overlaps(0x1_3000, 0x2000));
        // A guard is a whole 64 KiB block, even past the piece's last byte.
        assert!(table.overlaps(0x1_4000, 0x2000));
        assert!(!table.overlaps(0x2_0000, 0x2000));
        assert!(!table.overlaps(0x1_0000, 0));
        assert_eq!(table.size(), (1, 0x4000));
    }

    #[test]
    fn a_fault_anywhere_in_a_guarded_block_finds_its_piece() {
        use crate::watch::BLOCK;
        let at = BLOCK + 0x1000;
        let mut table = Table::default();
        table.insert(piece(at, 0x1000, 0));
        let elsewhere = at + 0x2000;
        assert!(table.first_covering(elsewhere).is_none());
        assert!(table.first_covering_block(elsewhere).is_some());
        assert!(table.overlaps(elsewhere, 0x1000));
        assert!(!table.overlaps(0, 0x1000));
    }

    #[test]
    fn the_exact_lookup_finds_no_piece_beside_its_bytes_in_a_guarded_block() {
        use crate::watch::BLOCK;
        let mut table = Table::default();
        let held = piece(BLOCK + 0x1000, 0x800, 0);
        table.insert(held.clone());
        let beside = [(BLOCK, 0x1000), (BLOCK + 0x1800, 0x1000), (2 * BLOCK - 4, 4)];
        for (at, len) in beside {
            // The guard covers the whole block: by block, a read there
            // meets the piece; byte-exact (`=3`) it does not.
            assert!(table.first_overlapping(at, len).is_some());
            assert!(table.first_newer(at, len).is_none(), "{at:#x}+{len:#x}");
        }
        assert!(table.newer_any(&beside).is_empty());
        assert_eq!(table.overlapping_any(&beside).len(), 1);
        let found = table.first_newer(BLOCK + 0x17ff, 0x10).expect("one held byte");
        assert!(Table::same(&found, &held));
        assert_eq!(table.newer_any(&[(BLOCK, 0x1001), (BLOCK + 0x1100, 1)]).len(), 1);
        // A fault anywhere in the block still finds the piece: the title
        // can touch any byte of a no-access block.
        assert!(table.first_covering_block(BLOCK + 0x8000).is_some());
    }

    #[test]
    fn pieces_may_not_share_a_guarded_block() {
        use crate::watch::BLOCK;
        let mut table = Table::default();
        table.insert(piece(BLOCK, 0x1000, 0));
        assert!(table.shares_blocks(BLOCK + 0x2000, 0x1000));
        assert!(!table.shares_blocks(2 * BLOCK, 0x1000));
    }

    #[test]
    fn age_and_size_and_destroy_have_their_own_causes() {
        let mut table = Table::default();
        table.insert(piece(0, 0x1000, 100));
        let due = table.due(100, 8, FAULT_BYTE_CAP);
        assert!(due.is_empty());
        let due = table.due(108, 8, FAULT_BYTE_CAP);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].0, super::Cause::Age);

        let mut small = Table::default();
        small.insert(piece(0, 0x1000, 100));
        let due = small.due(100, 8, 0x1000);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].0, super::Cause::Size);

        let mut gone = Table::default();
        gone.insert(piece(0, 0x1000, 100));
        gone.pieces[0].destroyed = true;
        let due = gone.due(100, 8, FAULT_BYTE_CAP);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].0, super::Cause::Destroy);
    }

    #[test]
    fn an_owned_piece_has_no_age_or_size_valve_but_goes_with_its_copy() {
        use crate::watch::BLOCK;
        let mut table = Table::default();
        let mut owned = piece(BLOCK, BLOCK, 100);
        owned.owned = true;
        table.insert(owned);
        assert!(table.due(10_000, 8, FAULT_BYTE_CAP).is_empty(), "no age");
        assert!(table.due(100, 8, 1).is_empty(), "no size, nor counted towards it");
        table.insert(piece(4 * BLOCK, 0x1000, 100));
        let due = table.due(100, 8, 0x1000);
        assert_eq!(due.len(), 1, "only the lazy piece is given back by size");
        assert!(!due[0].1.owned);
        table.pieces[0].destroyed = true;
        let due = table.due(100, 8, FAULT_BYTE_CAP);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].0, super::Cause::Destroy);
        assert!(due[0].1.owned);
    }

    #[test]
    fn a_fetched_piece_leaves_the_table() {
        let mut table = Table::default();
        let p = piece(0, 0x1000, 0);
        table.insert(p.clone());
        table.remove(&p);
        assert_eq!(table.size(), (0, 0));
        assert!(table.first_covering(0).is_none());
    }

    #[test]
    fn only_the_exact_value_turns_the_hand_off_on() {
        assert!(!parse_handoff(None));
        assert!(!parse_handoff(Some(std::ffi::OsStr::new("0"))));
        assert!(!parse_handoff(Some(std::ffi::OsStr::new("yes"))));
        assert!(parse_handoff(Some(std::ffi::OsStr::new("1"))));
    }

    #[test]
    fn a_handed_off_piece_is_claimed_and_waits_for_finish() {
        let mut table = Table::default();
        let p = piece(0x2_0000, 0x1000, 7);
        table.insert(p.clone());
        assert!(table.claim(&p));
        table.requests.push((Cause::TitleRead, p.clone()));

        assert!(table.claimed(&p));
        assert!(table.requested(&p));
        assert_eq!(table.size(), (1, 0x1000));

        // Taking the requests does not unclaim them: a fault arriving while
        // the landing thread is fetching waits for `finish` instead.
        let taken = std::mem::take(&mut table.requests);
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].0, Cause::TitleRead);
        assert!(table.claimed(&p));
        assert!(!table.requested(&p));
    }

    #[test]
    fn finishing_a_hand_off_removes_it_from_both_lists() {
        let mut table = Table::default();
        let p = piece(0x3_0000, 0x2000, 9);
        table.insert(p.clone());
        table.claim(&p);
        table.requests.push((Cause::Runtime, p.clone()));

        table.remove(&p);
        table.requests.retain(|(_, q)| !Table::same(q, &p));
        assert_eq!(table.size(), (0, 0));
        assert!(table.requests.is_empty());
        assert!(!table.claimed(&p));
    }
    #[test]
    fn lazy_claim_wait_releases_table_before_fetch_locks() {
        use std::sync::{Arc, Barrier, mpsc};
        use std::time::Duration;
        let p = piece(0x7_0000, 0x1000, 0);
        {
            let mut table = super::TABLE.lock().unwrap();
            table.insert(p.clone());
            table.claim(&p);
        }
        let barrier = Arc::new(Barrier::new(2));
        let ready = barrier.clone();
        let asked = p.clone();
        let waiter = std::thread::spawn(move || {
            ready.wait();
            super::fetch_one(&asked, Cause::Runtime)
        });
        barrier.wait();
        let (tx, rx) = mpsc::channel();
        let owner = std::thread::spawn(move || {
            // Same queue lock as the real fetch. Neither it nor TABLE can
            // remain owned by an asker sleeping on a claim.
            let _queue = crate::host::QUEUE_ORDER.lock().unwrap();
            let mut table = super::TABLE.lock().unwrap();
            table.remove(&p);
            drop(table);
            super::FETCHED.notify_all();
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(2)).expect("claim waiter retained a fetch lock");
        owner.join().unwrap();
        assert!(waiter.join().unwrap());
    }

    #[test]
    fn many_ranges_find_every_piece_they_touch_and_no_other() {
        const B: usize = crate::watch::BLOCK;
        let mut table = super::Table::default();
        table.insert(piece(0x100 * B, 2 * B, 0));
        table.insert(piece(0x200 * B, B, 0));
        table.insert(piece(0x300 * B, 4 * B, 0));
        // A range that ends in a piece's first block, one between pieces,
        // and one inside the last piece's third block.
        let found = table.overlapping_any(&[(0x100 * B - 8, 16), (0x250 * B, B), (0x302 * B + 5, 1)]);
        let titles: Vec<usize> = found.iter().map(|p| p.title).collect();
        assert_eq!(titles, vec![0x100 * B, 0x300 * B]);
        assert!(table.overlapping_any(&[(0x101 * B + B, B)]).is_empty());
        assert!(table.overlapping_any(&[]).is_empty());
        assert_eq!(table.overlapping_any(&[(0, usize::MAX / 2)]).len(), 3);
    }

    #[test]
    fn level_three_finds_held_bytes_not_held_blocks() {
        const B: usize = crate::watch::BLOCK;
        let mut table = Table::default();
        let p = piece(0x10 * B + 0x1000, 0x2000, 0);
        let q = piece(0x20 * B, 3 * B, 0);
        table.insert(p.clone());
        table.insert(q.clone());
        // The same block, but not a held byte.
        assert!(table.overlaps(0x10 * B, 0x100));
        assert!(table.first_newer(0x10 * B, 0x100).is_none());
        assert!(table.first_newer(0x10 * B + 0x2fff, 1).is_some());
        assert!(table.first_newer(0x10 * B + 0x3000, B).is_none());
        // A range over two blocks of one piece names it once; over both, both.
        let found = table.newer_any(&[(0x21 * B - 8, 16), (0x22 * B, 8)]);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].title, q.title);
        assert_eq!(table.newer_any(&[(0, 0x40 * B)]).len(), 2);
        assert!(table.newer_any(&[(0x10 * B, 0x1000)]).is_empty());
    }

    #[test]
    fn a_fetched_piece_leaves_its_holders_a_cpu_copy_and_a_gone_one_does_not() {
        const B: usize = crate::watch::BLOCK;
        let mut table = Table::default();
        let p = piece(0x30 * B, B, 0);
        let reader = Shadow::unbacked((0x30 * B) as u64, std::ptr::null_mut(), B as u64, true);
        table.insert(p.clone());
        table.dir.hold(reader.id(), 0x30 * B + 0x100, 0x200);
        table.note_holder(reader.id(), &reader);
        assert!(!table.dir.owes(reader.id(), 0x30 * B + 0x100, 0x200));
        assert!(table.dir.owes(reader.id(), 0x30 * B, 0x100));
        table.remove(&p);
        assert_eq!(table.resync.len(), 1);
        let (weak, lo, hi) = table.resync[0].clone();
        assert!(weak.upgrade().is_some_and(|s| std::sync::Arc::ptr_eq(&s, &reader)));
        assert_eq!((lo, hi), (0x30 * B + 0x100, 0x30 * B + 0x300));
        assert_eq!(table.dir.counts(), (0, 0));
        assert!(table.holders.is_empty());

        // Memory that went away owes no holder a copy.
        let mut table = Table::default();
        let p = piece(0x40 * B, B, 0);
        table.insert(p.clone());
        table.dir.hold(reader.id(), 0x40 * B, 0x10);
        table.note_holder(reader.id(), &reader);
        table.title_newest(&p, false);
        table.remove(&p);
        assert!(table.resync.is_empty());
        assert!(!table.dir.any_newer(0x40 * B, B));
    }

    #[test]
    fn lazy_size_valve_never_duplicates_an_owned_claim() {
        let mut table = Table::default();
        let p = piece(0x8_0000, 0x1000, 0);
        table.insert(p.clone());
        table.claim(&p);
        assert!(table.due(100, 1, 1).is_empty());
        table.unclaim(&p);
        assert_eq!(table.due(100, 1, 1).len(), 1);
    }

    #[test]
    fn lazy_merge_scope_is_nested_and_worker_local() {
        assert!(!super::MERGING.with(|m| m.get()));
        let outer = super::Merging::new();
        {
            let _inner = super::Merging::new();
            assert!(super::MERGING.with(|m| m.get()));
        }
        assert!(super::MERGING.with(|m| m.get()));
        std::thread::spawn(|| {
            assert!(!super::MERGING.with(|m| m.get()));
            let worker = super::Merging::new();
            assert!(super::MERGING.with(|m| m.get()));
            drop(worker);
            assert!(!super::MERGING.with(|m| m.get()));
        }).join().unwrap();
        drop(outer);
        assert!(!super::MERGING.with(|m| m.get()));
    }

}

thread_local! {
    static NO_FETCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives, [`ensure`] on this thread fetches nothing: for readers
/// that hold a copy's lock a fetch's merge needs (`Shadow::merge_page_under_writes`
/// under `merging` and `before`). They ask [`held_over`] before and after
/// their read and leave a page with a held piece for their next look.
pub(crate) struct NoFetch(bool);

impl NoFetch {
    pub(crate) fn enter() -> NoFetch {
        NoFetch(NO_FETCH.with(|c| c.replace(true)))
    }
}

impl Drop for NoFetch {
    fn drop(&mut self) {
        NO_FETCH.with(|c| c.set(self.0));
    }
}

/// Whether a held piece lies over `[at, at + len)` (title memory there is
/// older than the card's copy), without fetching it. With `=3` also when a
/// guarded block there has no other address to read it at ([`read_beside`]):
/// a read of it would fault.
pub(crate) fn held_over(at: usize, len: usize) -> bool {
    if !guards_on() || len == 0 || HELD.load(Ordering::Acquire) == 0 {
        return false;
    }
    if super::gpu_owned::aliases_any() && !super::gpu_owned::alias_ranges(at, len).is_empty() {
        return true;
    }
    if !GUARDED.maybe(at, len) {
        // No held piece guards a block there; the other test (a guarded
        // block with no other address) needs a guard there as well.
        return false;
    }
    let newer = {
        let table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        if alias_on() { table.dir.any_newer(at, len) } else { table.overlaps(at, len) }
    };
    newer || (alias_on() && crate::watch::lazy_any(at, len) && crate::inplace::beside(at, len).is_none())
}

/// `=3`: a runtime read of `[src, src + len)` into our own memory `dst`.
/// Held bytes in it are fetched first ([`ensure`], byte-exact). The other
/// bytes of a guarded block are current in title memory (the title cannot
/// write a no-access block, and no other piece shares it), but a plain read
/// at the title's address would fault on the guard, and the kernel's would
/// fail and read as zeros. So, when a guarded block is left in the range,
/// they are read at another address of the same pages: our own view of the
/// whole section (`crate::inplace::beside`), which is never guarded. True
/// if the bytes are in `dst`. False: read as before; if no such view was to
/// be had the guarding pieces were fetched by block first (as `=2` does),
/// unless this thread may not fetch ([`NoFetch`], [`Merging`]).
///
/// What it costs a read of a held block with no held byte: the table's
/// look, one look at the record of views, one copy. No fetch, no fault, no
/// asking of the write watch.
///
/// Locks: as [`ensure`]. The record of mappings is held for reading only
/// while the bytes are copied, and only if it can be had at once.
#[track_caller]
pub(crate) fn read_beside(dst: *mut u8, src: usize, len: usize) -> bool {
    ensure(src, len);
    if !alias_on() || len == 0 || !crate::watch::lazy_any(src, len) {
        return false;
    }
    if let Some(reading) = crate::watch::title_memory_reading_now()
        && let Some(beside) = crate::inplace::beside(src, len)
    {
        let done = super::read_plain(beside as *const u8, dst, len);
        drop(reading);
        if done {
            add(32, 1);
            add(33, len as u64);
            return true;
        }
    }
    add(34, 1);
    ensure_by(src, len, false, std::panic::Location::caller());
    false
}

/// `VICTORY_LAND_BATCH=1`: a runtime step that knows all the title memory it
/// is about to read ([`ensure_many`]: a submission's refreshes, its declared
/// and looked-at ranges, the ranges a compare brings back) brings every held
/// piece over it down in one fetch: one list, one fence, one wait, instead of
/// one each. Off unless asked for; read once.
pub(crate) fn batch_on() -> bool {
    alias_on() || crate::asked_for!("VICTORY_LAND_BATCH")
}

impl Table {
    /// The held pieces whose guarded blocks any of `ranges` (title address,
    /// bytes) touches.
    fn overlapping_any(&self, ranges: &[(usize, usize)]) -> Vec<Piece> {
        let block = crate::watch::BLOCK;
        let mut spans: Vec<(usize, usize)> =
            ranges.iter().filter(|r| r.1 > 0).map(|&(a, l)| (a / block, a.saturating_add(l - 1) / block)).collect();
        spans.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
        for (a, b) in spans {
            match merged.last_mut() {
                Some(last) if a <= last.1 + 1 => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        self.pieces
            .iter()
            .filter(|p| {
                let blocks = Self::blocks(p);
                // The last merged span that begins before the piece ends.
                let i = merged.partition_point(|s| s.0 < blocks.end);
                i > 0 && merged[i - 1].1 >= blocks.start
            })
            .cloned()
            .collect()
    }
}

/// [`ensure`] for many ranges at once ([`batch_on`]; without it, [`ensure`]
/// for each). Pieces another fetch owns are waited for, as in [`fetch_one`];
/// the rest are claimed together and fetched by `Host::fetch_lazy_batch`.
/// TABLE is not held across the fetch.
#[track_caller]
pub(crate) fn ensure_many(ranges: &[(usize, usize)]) {
    let caller = std::panic::Location::caller();
    if !guards_on() || ranges.is_empty() || MERGING.with(|m| m.get()) || HELD.load(Ordering::Acquire) == 0 {
        return;
    }
    if NO_FETCH.with(|c| c.get()) {
        return;
    }
    if !batch_on() {
        for &(at, len) in ranges {
            ensure_by(at, len, alias_on(), caller);
        }
        return;
    }
    let _asker = Asker::new();
    loop {
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        let mine = loop {
            let found = if alias_on() { table.newer_any(ranges) } else { table.overlapping_any(ranges) };
            if found.is_empty() {
                return;
            }
            let mine: Vec<Piece> = found.into_iter().filter(|p| !table.claimed(p)).collect();
            if !mine.is_empty() {
                for p in &mine {
                    table.claim(p);
                    super::gpu_owned::begin(p, true);
                }
                break mine;
            }
            // Only pieces another fetch owns: wait for one to finish.
            table = FETCHED.wait(table).unwrap_or_else(|e| e.into_inner());
        };
        drop(table);
        let started = std::time::Instant::now();
        let merging = Merging::new();
        let done = crate::host::host().is_some_and(|host| host.fetch_lazy_batch(&mine));
        drop(merging);
        add(Cause::Runtime.stat(), mine.len() as u64);
        add(19, started.elapsed().as_micros() as u64);
        add(22, 1);
        add(23, mine.len() as u64);
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        for p in &mine {
            if done {
                table.remove(p);
                table.requests.retain(|(_, q)| !Table::same(q, p));
            } else {
                table.unclaim(p);
                super::gpu_owned::failed(p);
            }
        }
        let (n, bytes) = table.size();
        HELD.store(n, Ordering::Release);
        set(20, n);
        set(21, bytes);
        drop(table);
        super::gpu_owned::release_aliases();
        FETCHED.notify_all();
        if !done {
            tracing::warn!(pieces = mine.len(), "guarded pieces could not be fetched together (VICTORY_LAND_BATCH=1)");
            return;
        }
        if super::gpu_who::on() {
            for p in mine.iter().filter(|p| p.owned) {
                let piece = (p.title, p.title + (p.hi - p.lo));
                let (at, len) = ranges
                    .iter()
                    .copied()
                    .find(|&(a, l)| a / crate::watch::BLOCK <= (piece.1 - 1) / crate::watch::BLOCK && piece.0 / crate::watch::BLOCK <= (a + l.max(1) - 1) / crate::watch::BLOCK)
                    .unwrap_or((piece.0, piece.1 - piece.0));
                super::gpu_who::runtime(caller, at, len, piece);
            }
        }
    }
}

// -- `=3`: card-to-card copies between overlapping copies -----------------------

/// Whether a copy can take held bytes card to card: it has a card side to
/// copy into and a CPU side whose refresh can leave them out. The others
/// (no card side, no CPU side yet, placed on title memory) fetch.
pub(crate) fn alias_target(shadow: &crate::shadow::Shadow) -> bool {
    shadow.carded() && !shadow.cpu_less() && !shadow.is_placed()
}

/// One card-to-card copy a refresh asked for: title bytes `[at, at + len)`
/// from the card side of the held piece's copy (`src`, the piece
/// `src_lo..src_hi` of it) to the card side of `dst`.
#[derive(Clone)]
pub(crate) struct Alias {
    pub(crate) src: Arc<crate::shadow::Shadow>,
    src_lo: usize,
    src_hi: usize,
    pub(crate) dst: Arc<crate::shadow::Shadow>,
    pub(crate) at: usize,
    pub(crate) len: usize,
}

impl Alias {
    /// Offsets of the bytes in the two buffers (a card side's offset is the
    /// title address less the copy's start).
    pub(crate) fn offsets(&self) -> (u64, u64) {
        let off = |s: &crate::shadow::Shadow| (self.at as u64) - s.span().0;
        (off(&self.src), off(&self.dst))
    }
}

/// Card copies asked for by refreshes and not yet recorded. A leaf lock.
static ALIASES: Mutex<Vec<Alias>> = Mutex::new(Vec::new());

/// `=3`: whether a refresh of the copy `id` over `[at, at + len)` must not
/// be skipped as having nothing new: bytes there are newer in a card side
/// the copy neither owns nor holds, and title memory has not changed.
pub(crate) fn owes(id: u64, at: usize, len: usize) -> bool {
    if !alias_on() || len == 0 || HELD.load(Ordering::Acquire) == 0 || !GUARDED.maybe(at, len) {
        return false;
    }
    TABLE.lock().unwrap_or_else(|e| e.into_inner()).dir.owes(id, at, len)
}

/// `=3`, at the start of a refresh of `[from, to)` (title addresses inside
/// the copy): which parts to read from title memory. `None`: all of it, as
/// below `=3`. Bytes newer in the copy's own card side, or held by it, are
/// left out. Bytes newer in another copy's card side are left out too and
/// queued as a card-to-card copy (the copy becomes a holder), apart from
/// those its shaders may be writing now (the refresh leaves those alone
/// anyway). A copy that cannot take a card copy ([`alias_target`]) fetches
/// the piece and copies the bytes from title memory here, since a refresh
/// that goes by the write watch would find nothing changed there.
///
/// Locks: the copy's pending ranges are read before TABLE; TABLE is held
/// only for the directory; the fetch and the copy run with no lock of ours,
/// as a refresh's own reads do.
pub(crate) fn alias_split(shadow: &crate::shadow::Shadow, from: usize, to: usize) -> Option<Vec<(usize, usize)>> {
    if !alias_on() || from >= to || HELD.load(Ordering::Acquire) == 0 || !GUARDED.maybe(from, to - from) {
        return None;
    }
    if MERGING.with(|m| m.get()) || NO_FETCH.with(|c| c.get()) {
        return None;
    }
    let id = shadow.id();
    let target = if alias_target(shadow) { shadow.arc() } else { None };
    let busy = if target.is_some() { shadow.pending_over(from, to) } else { Vec::new() };
    let mut cut: Vec<(usize, usize)> = Vec::new();
    let mut made: Vec<Alias> = Vec::new();
    let mut fetch: Vec<(usize, usize)> = Vec::new();
    {
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        let newer = table.dir.newer_in(id, from, to - from);
        if newer.is_empty() {
            return None;
        }
        for n in newer {
            if n.held {
                cut.push((n.lo, n.hi));
                add(26, (n.hi - n.lo) as u64);
                continue;
            }
            let Some(dst) = &target else {
                fetch.push((n.lo, n.hi));
                continue;
            };
            cut.push((n.lo, n.hi));
            // One copy per piece the bytes lie in (a run of blocks may
            // span two pieces of the same owner).
            let mut x = n.lo;
            while x < n.hi {
                let Some(p) = table.piece_of(n.owner, x).cloned() else { break };
                let end = (p.title + (p.hi - p.lo)).min(n.hi);
                for (a, b) in dir::minus(x, end, &busy) {
                    table.dir.hold(id, a, b - a);
                    made.push(Alias { src: p.shadow.clone(), src_lo: p.lo, src_hi: p.hi, dst: dst.clone(), at: a, len: b - a });
                }
                x = end;
            }
            table.note_holder(id, dst);
        }
    }
    if !made.is_empty() {
        add(24, made.len() as u64);
        add(25, made.iter().map(|a| a.len as u64).sum());
        ALIASES.lock().unwrap_or_else(|e| e.into_inner()).extend(made);
    }
    if !fetch.is_empty() {
        add(29, fetch.len() as u64);
        let ranges: Vec<(usize, usize)> = fetch.iter().map(|&(a, b)| (a, b - a)).collect();
        ensure_many(&ranges);
        for (a, b) in fetch {
            shadow.recopy(a, b);
        }
    }
    if cut.is_empty() {
        return None;
    }
    Some(dir::minus(from, to, &cut))
}

/// `=3`, for `Host::card_before` before its queue-order and card locks: the
/// card copies to record in this submission. A copy is given up when its
/// piece was fetched meanwhile (title memory has the bytes, and maybe newer
/// ones the CPU put there since), or when its destination compares in this
/// submission (`compares`: its CPU and card sides must be equal for the
/// compare). A given-up copy's piece is fetched if still held and its bytes
/// copied from title memory into the destination's CPU side, which sends
/// them up with the rest. Also makes the CPU copies holders are due
/// ([`take_resync`]).
pub(crate) fn take_aliases(compares: impl Fn(&crate::shadow::Shadow) -> bool) -> Vec<Alias> {
    if !alias_on() {
        return Vec::new();
    }
    let mut asked = std::mem::take(&mut *ALIASES.lock().unwrap_or_else(|e| e.into_inner()));
    asked.sort_by_key(|a| (Arc::as_ptr(&a.dst) as usize, a.at, a.len));
    asked.dedup_by(|a, b| Arc::ptr_eq(&a.dst, &b.dst) && a.at == b.at && a.len == b.len);
    let mut keep = Vec::with_capacity(asked.len());
    let mut given_up = Vec::new();
    {
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        for a in asked {
            let held = table.pieces.iter().any(|p| Arc::ptr_eq(&p.shadow, &a.src) && p.lo == a.src_lo && p.hi == a.src_hi);
            if held && !compares(&a.dst) {
                keep.push(a);
            } else {
                table.dir.unhold(a.dst.id(), a.at, a.len);
                given_up.push(a);
            }
        }
    }
    if !given_up.is_empty() {
        add(27, given_up.len() as u64);
        let ranges: Vec<(usize, usize)> = given_up.iter().map(|a| (a.at, a.len)).collect();
        ensure_many(&ranges);
        for a in &given_up {
            a.dst.recopy(a.at, a.at + a.len);
        }
    }
    for (shadow, at, len) in take_resync() {
        add(28, len as u64);
        shadow.recopy(at, at + len);
    }
    keep
}

/// Holders whose piece is in title memory now: their CPU sides still have
/// the older bytes (their card sides the newer ones). The caller copies the
/// bytes from title memory into them.
pub(crate) fn take_resync() -> Vec<(Arc<crate::shadow::Shadow>, usize, usize)> {
    if !alias_on() {
        return Vec::new();
    }
    let taken = std::mem::take(&mut TABLE.lock().unwrap_or_else(|e| e.into_inner()).resync);
    taken.into_iter().filter_map(|(w, lo, hi)| Some((w.upgrade()?, lo, hi - lo))).collect()
}

/// The frame line of `=3`.
fn log_alias(s: &[f64]) {
    let mb = |v: f64| v / (1 << 20) as f64;
    let ((blocks, holders), (pieces, bytes)) = {
        let table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        (table.dir.counts(), table.size())
    };
    tracing::info!(
        "lazy landing card to card per frame (VICTORY_LAND_LAZY=3): card copies asked {:.0} ({:.1} MB), of them given up for a fetch {:.0}; \
         refreshes left out {:.1} MB the copy's card side had; holders copied from title memory {:.1} MB; reads by copies \
         that cannot take a card copy {:.0}; runtime reads of a held block but no held byte {:.0}; directory now {} blocks, \
         {} holders, for {} pieces {:.1} MB held now; reads of a guarded block's other bytes at our own view of its pages \
         {:.0} ({:.1} MB), with no such view (fetched by block) {:.0}; fetches on the copy queue {:.0}, on the drawing \
         queue {:.0}",
        s[24],
        mb(s[25]),
        s[27],
        mb(s[26]),
        mb(s[28]),
        s[29],
        s[30],
        blocks,
        holders,
        pieces,
        mb(bytes as f64),
        s[32],
        mb(s[33]),
        s[34],
        s[35],
        s[36],
    );
}
