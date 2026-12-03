//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VICTORY_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Pages noted written whole since the last frame-rate line, by where:
/// a flush's guard batch, a written hook, the same pages shown elsewhere
/// (hook), a guard asking, the same pages shown elsewhere (beside).
static WHOLE_FROM: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) fn whole_from_stats() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| WHOLE_FROM[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VICTORY_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

/// Page ranges asked ahead, sorted by their first page, with the furthest
/// page any of them reaches up to there. [`AheadCover::covers`] answers in
/// one binary search instead of walking every range of a submission.
#[derive(Default)]
struct AheadCover(Vec<(usize, usize)>);

impl AheadCover {
    fn of(ranges: &[(usize, usize)]) -> Self {
        let mut ranges = ranges.to_vec();
        ranges.sort_unstable();
        let mut cover = Vec::with_capacity(ranges.len());
        let mut most = 0;
        for (first, last) in ranges {
            most = most.max(last);
            cover.push((first, most));
        }
        Self(cover)
    }

    fn covers(&self, first: usize, last: usize) -> bool {
        let i = self.0.partition_point(|&(a, _)| a <= first);
        i > 0 && self.0[i - 1].1 >= last
    }

    /// A range the caller just asked about, put in its place in the table.
    fn add(&mut self, first: usize, last: usize) {
        let i = self.0.partition_point(|&(a, _)| a <= first);
        let most = if i > 0 { self.0[i - 1].1.max(last) } else { last };
        self.0.insert(i, (first, most));
        for entry in &mut self.0[i + 1..] {
            entry.1 = entry.1.max(most);
        }
    }
}

/// Whether the ranges a submission asked about are looked up in a table
/// (`VICTORY_WATCH_ASK_INDEX=1`; off: walk them for every refresh).
///
/// The write watch was asked 7.1 ms on the submitting thread a frame, of
/// which finding what to ask was only 0.9: thousands of refreshes each
/// walked the same handful of asked ranges. The table is rebuilt whenever
/// those ranges change, and answers from the journal when it says they are
/// covered. It assumes nothing changes the ranges except the journal's own
/// calls here. If a range were added without rebuilding the table, a refresh
/// could be answered from the journal though the kernel was never asked
/// about its pages: stale bytes would go into a copy and show in the
/// picture. Off unless exactly `1`, read once.
#[inline(never)]
fn ask_index() -> bool {
    crate::asked_for!("VICTORY_WATCH_ASK_INDEX")
}

/// Whether a 64 KiB page that was written whole still keeps the stamps of
/// its 4 KiB parts (`VICTORY_WATCH_EXACT_PARTS=1`; off by default: the part
/// stamps of such a page are dropped, so every later write of any of its
/// parts is reported as the whole page).
///
/// A round that compares descriptor records asks for the changed bytes of a
/// placed heap through [`Tracked::take`]. When a page was once written whole
/// (a table the title rebuilt), the journal forgot its parts: one 4 KiB
/// write later read 64 KiB, a pageful of neighbours that the write watch had
/// not named. Keeping the stamps costs sixteen words a page and cannot make
/// a page look cleaner than the kernel said it was: a part is reported only
/// when its stamp is newer than the one the caller took. Reading too little
/// here would leave a descriptor unchanged in the host heap, which could
/// show a stale texture or fault the card. Off unless exactly `1`, read
/// once.
#[inline(never)]
pub(crate) fn exact_parts() -> bool {
    crate::asked_for!("VICTORY_WATCH_EXACT_PARTS")
}

/// Of the pages [`Tracked::take`] handed out since the last line, how many
/// were reported as whole 64 KiB pages and how many as 4 KiB parts, with
/// [`exact_parts`] on.
pub(crate) static EXACT_PARTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Puts the parts an asking found written in `stamps`, leaving the others
/// as they were. A whole page (`parts == WHOLE`) stamps them all, so a later
/// asking that names one part alone can still be told from its neighbours.
fn stamp_parts(stamps: &mut [u64; PARTS], parts: u16, now: u64) {
    if parts == WHOLE {
        stamps.fill(now);
    } else {
        for (k, at) in stamps.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = now;
            }
        }
    }
}

impl Journal {
    /// The ranges the asking covers, with the lookup table rebuilt when the
    /// switch is on. All changes to `ahead` go through here, so a lookup can
    /// never outlive the ranges it describes.
    fn set_ahead(&mut self, ahead: Vec<(usize, usize)>) {
        if ask_index() {
            self.ahead_index = AheadCover::of(&ahead);
        }
        self.ahead = ahead;
        AHEAD_EPOCH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    /// Whether one asked range holds `[first, last)`.
    fn covers(&self, first: usize, last: usize) -> bool {
        if ask_index() && !self.ahead_index.0.is_empty() {
            return self.ahead_index.covers(first, last);
        }
        self.ahead.iter().any(|&(a, b)| a <= first && last <= b)
    }

    /// Puts what [`Pages::note`] found in the asking's bucket
    /// ([`dirty_index_on`]); the asking stands under this lock, so a consumer
    /// of the buckets never sees the asking's number without them.
    fn bucket(&mut self, now: u64, entries: Vec<(usize, u16)>) {
        if !entries.is_empty() {
            self.dirty.entry(now).or_default().extend(entries);
        }
    }

    /// The asking `now` stands: its number, and with it what it noted.
    fn stand(&mut self, now: u64) {
        self.ahead_asked = self.ahead_asked.max(now);
    }
}

impl Pages {
    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none), and
    /// the parts this asking found, for the buckets.
    fn note(&mut self, page: usize, parts: u16, now: u64) -> (u64, u16) {
        let before = self.written.insert(page, now).unwrap_or(0);
        bump(page);
        let mask = if !parts_on() || (parts == WHOLE && !exact_parts()) {
            self.parts.remove(&page);
            WHOLE
        } else {
            let all = self.parts.entry(page).or_insert([before; PARTS]);
            stamp_parts(all, parts, now);
            dirty_mask(all, now)
        };
        (before, mask)
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    let held = ReadSet::lock(mask_of(pages.iter().map(|p| p.0)));
    pages.iter().map(|&(page, taken)| held.of(page).parts_since(page, taken)).collect()
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

/// What stands for a submission, apart from the pages' stamps: the ranges
/// asked ahead, the number of the asking that stands, the buckets and the
/// memo. Small, and held for a moment; the stamps of the pages are in
/// [`SHARDS`].
struct Journal {
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    /// With `VICTORY_WATCH_ASK_INDEX`: the same ranges as a prefix-max
    /// table, rebuilt by [`Journal::set_ahead`].
    ahead_index: AheadCover,
    ahead_asked: u64,
    /// Pages written by each asking, with the parts that asking found. For
    /// the one consumer that keeps a cursor ([`dirty_pages`]): a bucket is
    /// taken when that consumer asks again, so walking it costs what was
    /// written since, not the size of `written`. Kept only with the switch.
    dirty: BTreeMap<u64, Vec<(usize, u16)>>,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
    // xseriesrecomp: VICTORY_WATCH_MEMO: with `kept`, kernel askings made
    // by `writes` so far in the submission: first page -> (last page,
    // the asking's number). A repeat inside one answers from the journal.
    memo: BTreeMap<usize, (usize, u64)>,
}

/// The stamps of the pages of some of the address space (see [`SHARDS`]).
struct Pages {
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
}

impl Pages {
    const fn new() -> Pages {
        Pages {
            written: BTreeMap::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
        }
    }
}

// xseriesrecomp: VICTORY_WATCH_SHARDS=<n> (1..=64; off = 1, read once) splits
// the pages' stamps over n locks by runs of CHUNK pages (page / CHUNK % n), so
// askings and faults of different ranges do not wait for one another. 1 is
// the old single lock. The rules that kept the one lock correct stay:
//  - a reader of a range holds the read locks of every shard the range
//    touches until it has read it, a writer the write locks of every shard
//    its notes touch until the last is in, both taken in ascending shard
//    order (no deadlock, and no half-noted answer is seen across shards);
//  - the control lock ([`JOURNAL`]) is taken before any shard, never under
//    one;
//  - an asking's notes go into the shards first and only then does the
//    control lock say it stands (its number, its buckets, its ranges): a
//    reader that finds the range covered finds the notes in, and a bucket
//    never lags the number a consumer is given.
fn shard_count() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_WATCH_SHARDS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1).clamp(1, MAX_SHARDS)
    })
}

/// Most shards.
const MAX_SHARDS: usize = 64;
/// Pages (64 KiB) in a run that one shard holds: 1 MiB. Short enough to
/// spread a heap over the shards, long enough that one copy's range touches
/// few.
const CHUNK: usize = 16;

/// The shard of `page` among `n`.
fn shard_of(page: usize, n: usize) -> usize {
    page / CHUNK % n
}

/// The shards `[first, last)` touches, a bit each.
fn mask_range(first: usize, last: usize, n: usize) -> u64 {
    let all = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
    if first >= last {
        return 0;
    }
    if n == 1 {
        return 1;
    }
    let (a, b) = (first / CHUNK, (last - 1) / CHUNK);
    if b - a + 1 >= n {
        return all;
    }
    (a..=b).fold(0, |m, c| m | 1u64 << (c % n))
}

/// The runs of `[first, last)` that each lie in one shard, in page order:
/// (shard, first, last).
fn runs(first: usize, last: usize, n: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut at = first;
    std::iter::from_fn(move || {
        if at >= last {
            return None;
        }
        let lo = at;
        let hi = last.min((lo / CHUNK + 1) * CHUNK);
        at = hi;
        Some((shard_of(lo, n), lo, hi))
    })
}

fn mask_of(pages: impl Iterator<Item = usize>) -> u64 {
    let n = shard_count();
    pages.fold(0, |m, page| m | 1u64 << shard_of(page, n))
}

static SHARDS: [RwLock<Pages>; MAX_SHARDS] = [const { RwLock::new(Pages::new()) }; MAX_SHARDS];

/// Read locks of the shards in a mask, held together.
struct ReadSet {
    held: [Option<std::sync::RwLockReadGuard<'static, Pages>>; MAX_SHARDS],
    n: usize,
}

impl ReadSet {
    fn lock(mask: u64) -> ReadSet {
        let mut held = [const { None }; MAX_SHARDS];
        for (k, slot) in held.iter_mut().enumerate() {
            if mask >> k & 1 != 0 {
                *slot = Some(match SHARDS[k].try_read() {
                    Ok(g) => g,
                    Err(_) => waited(1, || SHARDS[k].read().unwrap_or_else(|e| e.into_inner())),
                });
            }
        }
        ReadSet { held, n: shard_count() }
    }

    fn range_of(first: usize, last: usize) -> ReadSet {
        ReadSet::lock(mask_range(first, last, shard_count()))
    }

    /// The shard that holds `page`.
    fn of(&self, page: usize) -> &Pages {
        self.held[shard_of(page, self.n)].as_deref().expect("the shard of a page is locked before it is read")
    }

    /// The pages of `[first, last)` noted written, with their askings, in order.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        for (shard, lo, hi) in runs(first, last, self.n) {
            let pages = self.held[shard].as_deref().expect("locked");
            out.extend(pages.written.range(lo..hi).map(|(&p, &w)| (p, w)));
        }
        out
    }

    /// Whether `f` holds for every page of `[first, last)` noted written.
    fn all(&self, first: usize, last: usize, mut f: impl FnMut(usize, u64) -> bool) -> bool {
        runs(first, last, self.n).all(|(shard, lo, hi)| {
            self.held[shard].as_deref().expect("locked").written.range(lo..hi).all(|(&p, &w)| f(p, w))
        })
    }

    fn get(&self, page: usize) -> Option<u64> {
        self.of(page).written.get(&page).copied()
    }
}

/// Write locks of the shards in a mask, held together.
struct WriteSet {
    held: [Option<std::sync::RwLockWriteGuard<'static, Pages>>; MAX_SHARDS],
    n: usize,
}

impl WriteSet {
    fn lock(mask: u64) -> WriteSet {
        let mut held = [const { None }; MAX_SHARDS];
        for (k, slot) in held.iter_mut().enumerate() {
            if mask >> k & 1 != 0 {
                *slot = Some(match SHARDS[k].try_write() {
                    Ok(g) => g,
                    Err(_) => waited(2, || SHARDS[k].write().unwrap_or_else(|e| e.into_inner())),
                });
            }
        }
        WriteSet { held, n: shard_count() }
    }

    fn note(&mut self, page: usize, parts: u16, now: u64) -> (u64, u16) {
        let n = self.n;
        self.held[shard_of(page, n)].as_deref_mut().expect("the shard of a page is locked before it is noted").note(page, parts, now)
    }
}

/// Notes `pages` as found by asking `now`, each under the locks of its
/// shards. What the buckets need ([`dirty_index_on`]) is returned for the
/// caller to hand to [`Journal::bucket`] with the asking's number, which is
/// returned first.
fn note_all(pages: &[(usize, u16)]) -> (u64, Vec<(usize, u16)>) {
    let mut held = WriteSet::lock(mask_of(pages.iter().map(|p| p.0)));
    // The number is taken with the shards held, so that askings of the same
    // pages note them in the order of their numbers: a stamp never goes back.
    let now = next_asking();
    let want = dirty_index_on();
    let mut entries = Vec::new();
    for &(page, parts) in pages {
        let (_, mask) = held.note(page, parts, now);
        if want {
            entries.push((page, mask));
        }
    }
    (now, entries)
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    ahead: Vec::new(),
    ahead_index: AheadCover(Vec::new()),
    ahead_asked: 0,
    dirty: BTreeMap::new(),
    kept: false,
    memo: BTreeMap::new(),
});

// xseriesrecomp: with `VICTORY_WATCH_MEMO=1`, a range the kernel was asked
// about once while a submission's one asking stands (`kept`) is not asked
// again by the same submission: the journal already holds what the kernel
// found, and the asking's number is given as before. It is the same
// trade `VICTORY_ASK_ONCE` makes (writes by the title's other threads while
// the submission is prepared are seen by the next one); the runtime's own
// writes (`wrote`, `ask_once_end`) forget the memo.
fn memo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_MEMO").is_some_and(|v| v == "1"))
}

/// Whether a copy's stamp leans on the epochs of just its own pages instead
/// of one epoch for every write and bit change in the process
/// (`VICTORY_REFRESH_STAMP_RANGE=1`; off by default).
///
/// With one epoch, a page noted written anywhere ended the stamps of every
/// copy at once: none of the thousands of "nothing new" refreshes a frame
/// could repeat an answer. Here each 64 KiB page has a counter, bumped where
/// that page is noted written or one of its block bits changes, and a stamp
/// holds the sum of the counters of the pages it covers. A bump outside the
/// stamped range leaves the answer alone; one inside it invalidates it. The
/// sum is read before the journal is consulted, as the one epoch was, so a
/// note that lands in between still turns the answer into a no. Off unless
/// exactly `1`, read once.
pub(crate) fn stamp_range() -> bool {
    crate::asked_for!("VICTORY_REFRESH_STAMP_RANGE")
}

/// Counters of the changes that can turn an answer of [`nothing_new`] from
/// yes to no, one per page, in pieces made when first needed and never let
/// go. A piece holds the pages of 4 GiB; the table covers the process's
/// 128 TiB. The global [`EPOCH`] stays for the old, off path.
///
/// Each piece also keeps one counter per group of [`Epochs::GROUP`] pages,
/// bumped with any page of the group: the sum of a range reads the groups
/// it holds whole and the pages only at its ends (a stamp of a 174 MB heap
/// read 2,700 counters, now about 60). For a given range the counters read
/// are always the same ones, and every bump raises both, so the sum still
/// changes exactly when a page of the range is bumped.
struct Epochs([std::sync::atomic::AtomicPtr<EpochPiece>; Epochs::PIECES]);

/// The counters of one 4 GiB piece: its pages', and its groups'.
struct EpochPiece {
    pages: [std::sync::atomic::AtomicU64; Epochs::PAGES],
    groups: [std::sync::atomic::AtomicU64; Epochs::PAGES / Epochs::GROUP],
}

impl Epochs {
    /// Pages of a piece: 4 GiB of title memory.
    const PAGES: usize = 1 << 16;
    /// Pieces of the address space: 128 TiB, as in [`Bits`].
    const PIECES: usize = 1 << 15;
    /// Pages of a group: 4 MiB.
    const GROUP: usize = 64;

    const fn new() -> Epochs {
        Epochs([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Epochs::PIECES])
    }

    fn bump(&self, page: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let Some(place) = self.0.get(page / Epochs::PAGES) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<EpochPiece> = Box::new(EpochPiece {
                pages: [const { std::sync::atomic::AtomicU64::new(0) }; Epochs::PAGES],
                groups: [const { std::sync::atomic::AtomicU64::new(0) }; Epochs::PAGES / Epochs::GROUP],
            });
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        // SAFETY: null, or a piece made by `bump`, which is never freed.
        if let Some(piece) = unsafe { place.load(Acquire).as_ref() } {
            let at = page % Epochs::PAGES;
            piece.pages[at].fetch_add(1, SeqCst);
            piece.groups[at / Epochs::GROUP].fetch_add(1, SeqCst);
        }
    }

    /// [`Epochs::bump`] where the page's piece is made already, with no
    /// allocation (safe in the fault handler): a piece nobody made has no
    /// sum read from it ([`Epochs::make`] comes before every sum that a
    /// stamp keeps), so a change there ends no stamp.
    fn bump_made(&self, page: usize) {
        use std::sync::atomic::Ordering::{Acquire, SeqCst};
        // SAFETY: null, or a piece made by `bump`/`make`, never freed.
        if let Some(piece) = self.0.get(page / Epochs::PAGES).and_then(|p| unsafe { p.load(Acquire).as_ref() }) {
            let at = page % Epochs::PAGES;
            piece.pages[at].fetch_add(1, SeqCst);
            piece.groups[at / Epochs::GROUP].fetch_add(1, SeqCst);
        }
    }

    /// Makes the pieces of `[first, last)`, before a sum a stamp keeps.
    fn make(&self, first: usize, last: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut piece = first / Epochs::PAGES;
        while piece * Epochs::PAGES < last {
            let Some(place) = self.0.get(piece) else { return };
            if place.load(Acquire).is_null() {
                let made: Box<EpochPiece> = Box::new(EpochPiece {
                    pages: [const { std::sync::atomic::AtomicU64::new(0) }; Epochs::PAGES],
                    groups: [const { std::sync::atomic::AtomicU64::new(0) }; Epochs::PAGES / Epochs::GROUP],
                });
                let made = Box::into_raw(made);
                if place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire).is_err() {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                }
            }
            piece += 1;
        }
    }

    /// The sum of `[first, last)`'s counters. Missing pieces count as zeros.
    fn sum(&self, first: usize, last: usize) -> u64 {
        let mut sum = 0u64;
        let mut page = first;
        while page < last {
            let base = page / Epochs::PAGES * Epochs::PAGES;
            let until = last.min(base + Epochs::PAGES);
            // SAFETY: null, or a piece made by `bump`, which is never freed.
            let piece = self.0.get(page / Epochs::PAGES).and_then(|p| unsafe { p.load(std::sync::atomic::Ordering::Acquire).as_ref() });
            if let Some(piece) = piece {
                let load = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::SeqCst);
                let (mut at, end) = (page - base, until - base);
                while at < end {
                    if at.is_multiple_of(Epochs::GROUP) && at + Epochs::GROUP <= end {
                        sum = sum.wrapping_add(load(&piece.groups[at / Epochs::GROUP]));
                        at += Epochs::GROUP;
                    } else {
                        sum = sum.wrapping_add(load(&piece.pages[at]));
                        at += 1;
                    }
                }
            }
            page = until;
        }
        sum
    }
}

static PAGE_EPOCHS: Epochs = Epochs::new();

/// Counts the changes that can turn an answer of [`nothing_new`] from yes to
/// no: a page noted written, a bit of the blocks' tables changed. And, apart,
/// those of the asked ranges that answers without the bits lean on
/// (`VICTORY_REFRESH_STAMP`, [`crate::shadow::Shadow::nothing_new`]).
static EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static AHEAD_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The epochs of every write-watch note, landing and change of the ranges a
/// submission asked about, not just those of one copy's pages ([`EPOCH`],
/// [`AHEAD_EPOCH`]). `Shadow::stamp_global` names these with the copy's own
/// generation: read before the answer is reused ([`crate::shadow::refresh_global`]),
/// a change after the read can only make the cached yes miss, never let a
/// stale one stand for bytes written since.
pub(crate) fn global_stamp_epochs() -> (u64, u64) {
    (EPOCH.load(std::sync::atomic::Ordering::SeqCst), AHEAD_EPOCH.load(std::sync::atomic::Ordering::SeqCst))
}

/// The epochs a stamp of pages `[first, last)` leans on, read before the
/// answer they stamp is worked out: the pages' sum with
/// [`VICTORY_REFRESH_STAMP_RANGE`], the one epoch without it, and always the
/// asked ranges' epoch.
pub(crate) fn stamp_epochs(first: usize, last: usize) -> (u64, u64) {
    let epoch = if stamp_range() {
        PAGE_EPOCHS.sum(first, last)
    } else {
        EPOCH.load(std::sync::atomic::Ordering::SeqCst)
    };
    (epoch, AHEAD_EPOCH.load(std::sync::atomic::Ordering::SeqCst))
}

/// Whether `[start, end)` is known clean by the blocks' bits alone.
pub(crate) fn known_by_bits(start: usize, end: usize) -> bool {
    published(start, end)
}


/// A change of page `page` that can turn an answer of [`nothing_new`] into a
/// no: always the old epoch, and the page's own with the range switch.
fn bump(page: usize) {
    EPOCH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if stamp_range() {
        PAGE_EPOCHS.bump(page);
    } else if crate::adapt::on() {
        PAGE_EPOCHS.bump_made(page);
    }
}

/// `VICTORY_ADAPTIVE`: a change of block `page` that is no note of the
/// journal's and no bit of the guards' (one of `crate::adapt`'s blocks made
/// read-only or given its write access back). No allocation: called in the
/// fault handler.
pub(crate) fn touched(page: usize) {
    EPOCH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    PAGE_EPOCHS.bump_made(page);
}

/// `VICTORY_ADAPTIVE`: block `page`'s change counter (0 where none was
/// made): moved by every note of the journal there, every change of the
/// guards' bits there and every block of `crate::adapt` made read-only or
/// opened there. Read after [`make_counters`] it moves with every such
/// change after the read.
pub(crate) fn block_counter(page: usize) -> u64 {
    // SAFETY: null, or a piece made by `bump`/`make`, never freed.
    PAGE_EPOCHS.0.get(page / Epochs::PAGES).and_then(|p| unsafe { p.load(std::sync::atomic::Ordering::Acquire).as_ref() }).map_or(0, |piece| {
        piece.pages[page % Epochs::PAGES].load(std::sync::atomic::Ordering::SeqCst)
    })
}

/// Makes the counters of blocks `[first, last)` ([`block_counter`]).
pub(crate) fn make_counters(first: usize, last: usize) {
    PAGE_EPOCHS.make(first, last);
}

/// `VICTORY_ADAPTIVE`: the sum of the change counters of the blocks that
/// hold `[start, end)`: moved by every note of the journal there (a page an
/// asking found written, ours, the kernel's, a landing), every change of
/// the guards' bits there and every block of `crate::adapt` made read-only
/// or opened there. Read before a copy proves itself current, it stays the
/// same exactly while none of that happened to the copy's blocks
/// (`Shadow::stamp_quiet`).
#[cfg(test)]
pub(crate) fn quiet_epoch(start: usize, end: usize) -> u64 {
    if start >= end {
        return 0;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    PAGE_EPOCHS.make(first, last);
    PAGE_EPOCHS.sum(first, last)
}

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()))
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_write() {
        return j;
    }
    waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()))
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

#[cfg(feature = "diagnostics")]
fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    got
}

#[cfg(not(feature = "diagnostics"))]
fn waited<T>(_: usize, f: impl FnOnce() -> T) -> T {
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    let [locked, waiting, holding, unlocked, opening, fell] =
        std::array::from_fn(|i| FAULTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    format!(
        "ranges held {}, journal read {}, journal noted in {}, guards {}; write faults opened under the guards' lock {locked:.0} \
         ({:.2} ms waiting for it, {:.2} ms holding it), without it {unlocked:.0} ({:.2} ms), going the locked way after all \
         {fell:.0} (VICTORY_FAULT_UNLOCKED)",
        of(0),
        of(1),
        of(2),
        of(3),
        waiting / 1e6,
        holding / 1e6,
        opening / 1e6
    )
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Pages `[first, last)` held in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| a < last && first < b) {
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| a < last && first < b) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.push((first, last));
        Asking(first, last)
    }

    /// Everything: an asking for a whole submission.
    fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.iter().position(|&r| r == (self.0, self.1)) {
            held.swap_remove(i);
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
/// With `VICTORY_ADAPTIVE` blocks read-only by our hand are left out (they
/// were not written: it would have faulted), and quiet ones made so
/// ([`crate::adapt::ask`]).
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    if crate::adapt::on() {
        let answer = crate::adapt::ask(first, last, kernel_written_raw);
        if answer.is_none() {
            let orphans = crate::adapt::take_orphans();
            if !orphans.is_empty() {
                orphans_noted(&orphans);
            }
        }
        return answer;
    }
    kernel_written_raw(first, last)
}

/// When the kernel asking now under way began ([`since_base_ns`]), 0 for
/// none: for the profile's phase (an asking that has waited long).
static ASKING_SINCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn since_base_ns() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// Whether a kernel asking has been under way for half a millisecond or more.
pub(crate) fn asking_long() -> bool {
    let since = ASKING_SINCE.load(std::sync::atomic::Ordering::Relaxed);
    since != 0 && since_base_ns().saturating_sub(since) >= 500_000
}

/// The kernel's askings since the last frame line by how long each took
/// (under 5, 20, 100, 1000 microseconds, more): calls and nanoseconds.
pub(crate) static KERNEL_ASK_TIMES: [[std::sync::atomic::AtomicU64; 2]; 5] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 5];

/// Pages the kernel named written (and reset) in an asking that failed as a
/// whole ([`crate::adapt::take_orphans`]), since the last frame line.
pub(crate) static ORPHANS_NOTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes pages found written by a failed asking's earlier calls, as an
/// asking of their own (as [`wrote`] does for ours): the copies over them
/// take them again. The caller holds the range ([`Asking`]); no journal
/// lock is held here.
fn orphans_noted(pages: &[(usize, u16)]) {
    ORPHANS_NOTED.fetch_add(pages.len() as u64, std::sync::atomic::Ordering::Relaxed);
    note_hot(pages);
    let (now, entries) = note_all(pages);
    let mut j = journal_mut();
    j.memo.clear();
    j.stand(now);
    j.bucket(now, entries);
}

/// [`kernel_written`], every block asked.
/// The kernel's write-watch askings since the last frame-rate line, by the
/// size they cover (up to 1 MiB, 16 MiB, 256 MiB, more): calls, nanoseconds,
/// MiB covered, pages found written.
pub(crate) static KERNEL_ASKS: [[std::sync::atomic::AtomicU64; 4]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 4];

/// The kernel's write-watch askings since the last frame-rate line by how
/// they ended (failed, nothing written, pages found): calls, nanoseconds,
/// pages found.
pub(crate) static KERNEL_ASK_KIND: [[std::sync::atomic::AtomicU64; 3]; 3] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 3];

thread_local! {
    /// Which caller the kernel askings of this thread are made for (see
    /// [`KERNEL_SITE`]).
    static SITE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Runs `f` with this thread's askings counted for `site`.
fn at_site<T>(site: u8, f: impl FnOnce() -> T) -> T {
    let before = SITE.replace(site);
    let out = f();
    SITE.set(before);
    out
}

/// The kernel's askings since the last frame line by caller (other, ask
/// ahead, flush, the submission's rest, a copy's own `writes`) and outcome
/// (failed, nothing written, written): calls and nanoseconds.
pub(crate) static KERNEL_SITE: [[[std::sync::atomic::AtomicU64; 2]; 3]; 5] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 3] }; 5];

pub(crate) fn kernel_written_raw(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let census = crate::access::on().then(std::time::Instant::now);
        let timed = std::time::Instant::now();
        ASKING_SINCE.store(since_base_ns().max(1), std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the answer buffer holds `count` entries.
        let failed = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        ASKING_SINCE.store(0, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, started.elapsed().as_nanos() as u64);
        }
        {
            // Every build: the kernel's askings by the size they cover.
            let bytes = (last - first) * PAGE;
            let bucket = match bytes {
                b if b <= 1 << 20 => 0,
                b if b <= 16 << 20 => 1,
                b if b <= 256 << 20 => 2,
                _ => 3,
            };
            KERNEL_ASKS[bucket][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KERNEL_ASKS[bucket][1].fetch_add(timed.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            KERNEL_ASKS[bucket][2].fetch_add((bytes >> 20) as u64, std::sync::atomic::Ordering::Relaxed);
            KERNEL_ASKS[bucket][3].fetch_add(if failed { 0 } else { count as u64 }, std::sync::atomic::Ordering::Relaxed);
            // By outcome: failed, found nothing, found written pages.
            let kind = if failed { 0 } else if count == 0 { 1 } else { 2 };
            KERNEL_ASK_KIND[kind][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KERNEL_ASK_KIND[kind][1].fetch_add(timed.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            KERNEL_ASK_KIND[kind][2].fetch_add(if failed { 0 } else { count as u64 }, std::sync::atomic::Ordering::Relaxed);
            let ns = timed.elapsed().as_nanos() as u64;
            let slot = match ns {
                n if n < 5_000 => 0,
                n if n < 20_000 => 1,
                n if n < 100_000 => 2,
                n if n < 1_000_000 => 3,
                _ => 4,
            };
            KERNEL_ASK_TIMES[slot][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KERNEL_ASK_TIMES[slot][1].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
            let site = usize::from(SITE.get()).min(4);
            KERNEL_SITE[site][kind][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KERNEL_SITE[site][kind][1].fetch_add(timed.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        if failed {
            return None;
        }
        if let Some(census) = census {
            use crate::access::census::{Looked, count};
            count(Looked::Asked, first * PAGE, (last - first) * PAGE, census.elapsed().as_micros() as u64);
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
        }
        if dirty_census() {
            dirty_census_note(&found[..count]);
        }
        let mut pages: Vec<(usize, u16)> = Vec::new();
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match pages.last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        Some(pages)
    })
}

/// Whether the 4 KiB pages the kernel names written (and resets) are sorted by
/// what else is known of them (`VICTORY_DIRTY_CENSUS=1`; a measurement: off
/// unless exactly `1`, read once). See [`DIRTY_CENSUS`].
fn dirty_census() -> bool {
    crate::asked_for!("VICTORY_DIRTY_CENSUS")
}

/// Since the last frame line, the pages the kernel named written: all; of
/// them landed by us this frame or the one before; named already this frame
/// (reset more than once a frame); named in the frame before (written every
/// frame); named some frame before that; never named before.
pub(crate) static DIRTY_CENSUS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The frame each 4 KiB page was last named written in ([`dirty_census`]).
static DIRTY_SEEN: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// Pages named written since the last frame line by MiB of address, with the
/// count of them named again in the same frame and in the frame before.
pub(crate) static DIRTY_BY_MIB: Mutex<BTreeMap<usize, [u64; 3]>> = Mutex::new(BTreeMap::new());

fn dirty_census_note(found: &[usize]) {
    use std::sync::atomic::Ordering::Relaxed;
    let frame = crate::frame::current();
    let (now, before) = (Landed::stamp(frame), Landed::stamp(frame.saturating_sub(1)));
    let mut c = [0u64; 6];
    let mut by: Vec<(usize, usize)> = Vec::with_capacity(found.len());
    for &at in found {
        let page = at / KERNEL_PAGE;
        c[0] += 1;
        if LANDED.since(page, frame.saturating_sub(1), frame) {
            c[1] += 1;
        }
        let seen = DIRTY_SEEN.get(page);
        let class = if seen == now {
            2
        } else if seen == before && frame > 0 {
            3
        } else if seen != 0 {
            4
        } else {
            5
        };
        c[class] += 1;
        DIRTY_SEEN.note(page, frame);
        by.push((at >> 20, class));
    }
    for (i, n) in c.into_iter().enumerate() {
        DIRTY_CENSUS[i].fetch_add(n, Relaxed);
    }
    let mut map = DIRTY_BY_MIB.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for (mib, class) in by {
        let e = map.entry(mib).or_default();
        e[0] += 1;
        if class == 2 {
            e[1] += 1;
        } else if class == 3 {
            e[2] += 1;
        }
    }
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;

/// [`AHEAD_GAP`], or `VICTORY_AHEAD_GAP_KB` (KiB, at least one 64 KiB page;
/// read once). A kernel asking costs about 6.6 ns per 4 KiB page of the range
/// it covers, clean or written, with or without the reset (measured on the
/// test PC, 02/12), and about 3 us a call: the gaps an 8 MiB join walks cost
/// more than the calls it saves (run 796: ~20% of the submitting thread in the
/// kernel's askings).
fn ahead_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("VICTORY_AHEAD_GAP_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(AHEAD_GAP, |kb| (kb << 10).div_ceil(PAGE).max(1))
    })
}
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits: the kernel would refuse the
        // asking (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if journal().kept {
        return;
    }
    let _all = Asking::hold_all();
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + ahead_gap()
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        at_site(1, || ask_run(&pieces[i..k], &mut asked, &mut written));
        i = k;
    }
    note_hot(&written);
    let (now, entries) = note_all(&written);
    let mut j = journal_mut();
    j.stand(now);
    j.bucket(now, entries);
    j.set_ahead(asked);
}

/// Whether a flush of refreshes asks the kernel once for everything its
/// copies refresh, single ranges too (`VICTORY_ASK_FLUSH=1`; off unless
/// exactly `1`, read once).
///
/// [`ask_ahead`] leaves out a range that lies alone within its gap (it is
/// "left to `writes`"), returns at once while a submission's one asking
/// stands ([`ask_once`]) even for ranges that asking did not hold, and
/// is not made at all by the refreshes ahead of writes. Every copy those
/// leave then asks the kernel itself inside its update (17-22 ms a frame
/// of the threads' time in the refresh timers, one call and one lock round
/// each), after a step of ours ended the submission's asking
/// ([`ask_once_end`]) most of all. With the switch a flush first asks, in
/// one pass, about the union of the ranges of the copies that will update
/// (sorted, merged by [`AHEAD_GAP`]) that the asking standing does not
/// hold already, single ranges too, and adds them to what stands; the
/// answers stay in the journal until the asking ends, so no update of the
/// flush asks the kernel for them again.
///
/// What changes: a write by the title's other threads between this asking
/// and an update's copy is seen by the next asking, as with
/// `VICTORY_ASK_ONCE`. The asking that stands gets a new number, as in
/// `ask_rest`, so that copies taken under the older one are not believed
/// current for pages the new asking found written. View memory guarded by
/// us and memory that is not write-watched are not asked here (as in
/// [`ask_ahead`]): those updates ask for themselves.
pub(crate) fn ask_flush_on() -> bool {
    crate::asked_for!("VICTORY_ASK_FLUSH")
}

/// Askings made by [`writes`] for a guarding caller (the copies' updates)
/// since the last frame line: that went to the kernel, that went to the
/// guards (view memory read-only by our hand), answered from the asked
/// ranges, answered by the blocks' bits.
pub(crate) static INSIDE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// [`ask_ahead`] for a flush (`VICTORY_ASK_FLUSH`, [`ask_flush_on`]).
pub(crate) fn ask_flush(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = {
        let j = journal();
        ranges
            .iter()
            .filter(|r| r.0 < r.1 && !published(r.0, r.1))
            .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
            .filter(|&(first, last)| !j.covers(first, last))
            .collect()
    };
    if pieces.is_empty() {
        return;
    }
    pieces.sort_unstable();
    let _all = Asking::hold_all();
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len() && pieces[k].0 <= last + ahead_gap() && last.max(pieces[k].1) - first <= AHEAD_MAX {
            last = last.max(pieces[k].1);
            k += 1;
        }
        at_site(2, || crate::adapt::parallel_scope(|| ask_pieces(&pieces[i..k], &mut asked, &mut written)));
        i = k;
    }
    if asked.is_empty() {
        return;
    }
    note_hot(&written);
    // A number of its own (see `ask_rest`).
    let (now, entries) = note_all(&written);
    let mut j = journal_mut();
    j.stand(now);
    j.bucket(now, entries);
    let mut ahead = std::mem::take(&mut j.ahead);
    ahead.extend(asked);
    j.set_ahead(ahead);
}

/// The guards asked for a flush's ranges in one pass ([`guard_batch_on`]),
/// after [`ask_flush`]: what the title wrote of the view memory the guards
/// hold goes in the journal and the ranges in what stands asked, so that the
/// updates answer from them. Ranges the kernel asked, that are not view
/// memory the guards hold, or that the bits know clean are left as they are.
pub(crate) fn ask_guards_flush(ranges: &[(usize, usize)]) {
    if !light() {
        return;
    }
    let mut pieces: Vec<(usize, usize)> = {
        let j = journal();
        ranges
            .iter()
            .filter(|r| r.0 < r.1 && !published(r.0, r.1))
            .map(|&(start, end)| (start / BLOCK, end.div_ceil(BLOCK)))
            .filter(|&(first, last)| !j.covers(first, last))
            .collect()
    };
    if pieces.is_empty() {
        return;
    }
    if soft().is_none() {
        for &(first, last) in &pieces {
            materialize(first * BLOCK, (last - first) * BLOCK);
        }
    }
    install();
    pieces.sort_unstable();
    pieces.dedup();
    let _all = Asking::hold_all();
    // Which are guarded view memory (the first block the guards hold, as in
    // `guard`), merged where they touch, and what is not yet known clean.
    let mut merged: Vec<(usize, usize)> = Vec::new();
    let mut unsure: Vec<(usize, Vec<usize>)> = Vec::new();
    // `VICTORY_GUARD_BATCH_OPEN`: a range whose first block is open (the
    // title wrote it, a fault opened it, nothing guarded it again yet) is
    // view memory as well when Windows says so, as `guard` asks it of a
    // range it does not know. Asked here with no lock held.
    let open_views: Vec<bool> = if guard_batch_open() {
        pieces.iter().map(|&(first, last)| !PROTECTED.any(first, first + 1) && is_view(first * BLOCK, last * BLOCK)).collect()
    } else {
        Vec::new()
    };
    {
        let g = guards_timed();
        for (i, &(first, last)) in pieces.iter().enumerate() {
            if !(PROTECTED.any(first, first + 1)
                || g.protected.contains(first)
                || g.absent.contains(first)
                || open_views.get(i).copied().unwrap_or(false))
            {
                continue;
            }
            match merged.last_mut() {
                Some(m) if first <= m.1 => m.1 = m.1.max(last),
                _ => merged.push((first, last)),
            }
        }
        for &(first, last) in &merged {
            if clean_or_lazy(&g, first, last) && !BESIDE.any(first, last) && !unsettled(first, last) {
                continue;
            }
            unsure.push((first, g.absent.range(first..last).filter(|block| !g.held.contains(*block)).collect()));
        }
    }
    if merged.is_empty() {
        return;
    }
    let came: Vec<(usize, bool)> = unsure.into_iter().flat_map(|(first, blocks)| recheck_absent(first, blocks)).collect();
    let rest = rest();
    let mut g = guards_timed();
    let frame = crate::frame::current();
    let mut written = Vec::new();
    for &(first, last) in &merged {
        let blocks = written_blocks(&mut g, &came, first, last);
        if guard_lazy_on() {
            g.warm(first, last, &blocks, frame);
        }
        written.extend(blocks);
    }
    let g = protect_written(g, &written, rest, Some(BATCH_RUNS));
    drop(g);
    #[cfg(feature = "diagnostics")]
    for &(first, last) in &merged {
        crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    }
    {
        WHOLE_FROM[0].fetch_add(written.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let (now, entries) = note_all(&written.iter().map(|&page| (page, WHOLE)).collect::<Vec<_>>());
        let mut j = journal_mut();
        j.stand(now);
        j.bucket(now, entries);
        let mut ahead = std::mem::take(&mut j.ahead);
        ahead.extend(merged);
        j.set_ahead(ahead);
    }
    publish(&written);
}

/// [`ask_run`], a piece that lies alone asked too.
fn ask_pieces(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    if pieces.len() < 2 {
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_pieces(a, asked, written);
    ask_pieces(b, asked, written);
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VICTORY_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("VICTORY_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round.is_multiple_of(64) {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = journal_mut();
    if !j.kept {
        j.set_ahead(Vec::new());
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    crate::adapt::submitting();
    ask_once_end();
    ask_ahead(ranges);
    // `ask_ahead` may return early; the memo starts empty for each submission.
    journal_mut().memo.clear();
    ask_rest(ranges);
}

/// [`ask_once`] after its [`ask_ahead`]: what that left to `writes`, and the
/// asking stands.
fn ask_rest(ranges: &[(usize, usize)]) {
    let _all = Asking::hold_all();
    let mut ahead = {
        let mut j = journal_mut();
        std::mem::take(&mut j.ahead)
    };
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    // The rest of the submission's ranges are checked against what the
    // first asking covered, and against each other; with the index they are
    // a table lookup instead of a walk of the ranges found so far.
    let mut cover = ask_index().then(|| AheadCover::of(&ahead));
    let mut written = Vec::new();
    for &(start, end) in ranges {
        if start >= end || published(start, end) {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let covered = match &cover {
            Some(cover) => cover.covers(first, last),
            None => ahead.iter().any(|&(a, b)| a <= first && last <= b),
        };
        if !covered
            && let Some(pages) = at_site(3, || kernel_written(first, last))
        {
            written.extend(pages);
            ahead.push((first, last));
            if let Some(cover) = &mut cover {
                cover.add(first, last);
            }
        }
    }
    note_hot(&written);
    // A number of its own, and the one this asking stands under: between
    // the two parts another thread may have asked about a range of the
    // second, copied it, and the title written it since. Under the first
    // part's number that write was older than the copy, and never copied.
    let (now, entries) = note_all(&written);
    let mut j = journal_mut();
    j.stand(now);
    j.bucket(now, entries);
    j.kept = !ahead.is_empty();
    j.set_ahead(ahead);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    {
        let mut j = journal_mut();
        j.memo.clear();
        if j.kept {
            j.kept = false;
            j.set_ahead(Vec::new());
        }
    }
    rearm_deferred();
}

/// The view blocks whose guard [`protect_written`] left for the end of the
/// submission (`VICTORY_ADAPTIVE`, written again and again): made read-only
/// now, each run of neighbours in one call, and left not clean, so that the
/// next asking tells them written once more (a write between the last copy
/// and this guard is not lost) and makes them clean with no call.
pub(crate) fn rearm_deferred() {
    let mut blocks = crate::adapt::take_deferred();
    if blocks.is_empty() {
        return;
    }
    let began = crate::adapt::clock();
    rearm(&mut blocks);
    crate::adapt::timed(crate::adapt::Part::Rearm, began);
}

fn rearm(blocks: &mut Vec<usize>) {
    let blocks = std::mem::take(blocks);
    let mut blocks = blocks;
    blocks.sort_unstable();
    blocks.dedup();
    let mut g = guards_timed();
    let mut runs = 0;
    let mut run: Option<(usize, usize)> = None;
    let flush = |g: &mut Guards, run: (usize, usize)| {
        crate::adapt::rearmed(1, run.1 - run.0);
        protect(g, run.0, run.1);
        for block in run.0..run.1 {
            if g.protected.contains(block) {
                g.clean.remove(block);
                PUBLISHED.clear(block);
            }
        }
    };
    for block in blocks {
        let fit = !g.protected.contains(block)
            && !g.absent.contains(block)
            && !g.foreign.contains(&block)
            && !g.left_alone(block)
            && !g.lazy.contains(block)
            && !unsettled(block, block + 1);
        match run {
            Some((from, to)) if fit && to == block => run = Some((from, block + 1)),
            _ => {
                if let Some(r) = run.take() {
                    flush(&mut g, r);
                    runs += 1;
                    if runs % BATCH_RUNS == 0 {
                        drop(g);
                        g = guards_timed();
                    }
                }
                if fit {
                    run = Some((block, block + 1));
                }
            }
        }
    }
    if let Some(r) = run {
        flush(&mut g, r);
    }
}

/// Whether every block of `[first, last)` is known by its bits (view memory
/// guarded clean when `views`, a held piece, a write-watched block read-only
/// by `VICTORY_ADAPTIVE`), or lies in a range the submission's asking
/// covers, and not all of it is unknown.
fn partly_known_covered(first: usize, last: usize, views: bool) -> bool {
    let runs = unknown_runs(first, last, views);
    if runs.is_empty() {
        return first < last;
    }
    if runs.len() == 1 && runs[0] == (first, last) {
        return false;
    }
    let j = journal();
    runs.iter().all(|&(a, b)| j.covers(a, b))
}

/// Whether every block of `[first, last)` is known by its bits (as in
/// [`partly_known_covered`]) or lies in a range the asking that stands
/// covers: what `Shadow::stamp_quiet` needs besides its counters.
/// No allocation, and the journal's lock only when a block is not known.
pub(crate) fn known_or_covered(first: usize, last: usize) -> bool {
    if first >= last {
        return false;
    }
    let mut j: Option<std::sync::RwLockReadGuard<'static, Journal>> = None;
    let mut run: Option<(usize, usize)> = None;
    let covered = |a: usize, b: usize, j: &mut Option<std::sync::RwLockReadGuard<'static, Journal>>| {
        j.get_or_insert_with(journal).covers(a, b)
    };
    for word in first / 64..last.div_ceil(64) {
        let want = in_word(word * 64, first, last);
        let unknown = want & !known_word(word, first, last, true);
        for bit in BitsOf(unknown) {
            let block = word * 64 + bit;
            match run {
                Some((a, b)) if b == block => run = Some((a, block + 1)),
                Some((a, b)) => {
                    if !covered(a, b, &mut j) {
                        return false;
                    }
                    run = Some((block, block + 1));
                }
                None => run = Some((block, block + 1)),
            }
        }
    }
    run.is_none_or(|(a, b)| covered(a, b, &mut j))
}

/// The known blocks of word `word` of `[first, last)` ([`partly_known_covered`]).
fn known_word(word: usize, first: usize, last: usize, views: bool) -> u64 {
    let want = in_word(word * 64, first, last);
    let bits = if views && light() { (PUBLISHED.word(word) | LAZY.word(word)) & !BESIDE.word(word) } else { 0 };
    (bits | crate::adapt::armed_word(word, first, last)) & want
}

/// The runs of `[first, last)` not known by their bits, in order.
pub(crate) fn unknown_runs(first: usize, last: usize, views: bool) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let want = in_word(word * 64, first, last);
        let unknown = want & !known_word(word, first, last, views);
        for bit in BitsOf(unknown) {
            let block = word * 64 + bit;
            match runs.last_mut() {
                Some(r) if r.1 == block => r.1 = block + 1,
                _ => runs.push((block, block + 1)),
            }
        }
    }
    runs
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    crate::zerocopy::title_writes(at, len);
    if len == 0 || !journal().kept {
        return;
    }
    WHOLE_FROM[1].fetch_add((at.saturating_add(len).div_ceil(PAGE) - at / PAGE) as u64, std::sync::atomic::Ordering::Relaxed);
    let mut pages: Vec<(usize, u16)> = (at / PAGE..at.saturating_add(len).div_ceil(PAGE)).map(|page| (page, WHOLE)).collect();
    for (_, others) in elsewhere(at, len) {
        WHOLE_FROM[2].fetch_add(others.len() as u64, std::sync::atomic::Ordering::Relaxed);
        pages.extend(others.into_iter().map(|other| (other / PAGE, WHOLE)));
    }
    let (now, entries) = note_all(&pages);
    let mut j = journal_mut();
    // The asking may have ended while the notes went in: they stand anyway
    // (a page counted written is only copied again).
    j.memo.clear();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.stand(now);
    j.bucket(now, entries);
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`]. Adds what was
/// asked to `asked` and the pages found written to `written`.
fn ask_run(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let (covered, number) = {
        let j = journal();
        (j.covers(first, last), j.ahead_asked)
    };
    covered.then(|| (number, ReadSet::range_of(first, last).range(first, last)))
}

/// Whether the journal keeps pages by the asking that wrote them, for the
/// consumer of [`dirty_pages`] (`VICTORY_REFRESH_DIRTY=1`; off by default,
/// read once, and only with [`once`]).
///
/// What it does: every note of a page adds it to that asking's bucket. A
/// consumer that keeps the last asking it saw gets only the buckets later
/// than it, in time proportional to what was written since. Without the
/// switch no buckets are kept, so an ordinary run pays no memory or time.
///
/// How a picture could break: a bucket can only hold what the journal was
/// told was written; a page written again is also in the newer bucket, and
/// a page written whole is a whole-page mask. Leaving out a write would make
/// a copy hold older bytes, so parts are taken from the stamps made at the
/// note itself, not from the current state of the page.
fn dirty_index_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(test)]
        {
            true
        }
        #[cfg(not(test))]
        {
            crate::host::refresh_dirty() && once()
        }
    })
}

/// The parts of one page stamped by asking `at`, as a bit for each 4 KiB
/// part. Parts whose stamp is older were not written by this asking.
/// [`WHOLE`] means no part is known, as in [`Journal::parts_since`].
fn dirty_mask(stamps: &[u64; PARTS], at: u64) -> u16 {
    stamps.iter().enumerate().fold(0, |mask, (part, stamp)| if *stamp == at { mask | 1 << part } else { mask })
}

/// The pages written since `since`, with the parts the asking found, and the
/// asking the caller should keep for its next call. Only buckets later than
/// `since` are walked and taken; pages whose newest write is not later than
/// `since` were already handed out and are skipped. A page named by more
/// than one of those askings has its parts joined, so no write is lost.
/// Called once after a submission's asking ([`ask_once`]): unlike [`writes`]
/// it takes no range, so the caller maps the whole set to the copies it
/// covers once per submission, instead of asking for every copy's range.
pub(crate) fn dirty_pages(since: u64) -> (u64, Vec<(usize, u16)>) {
    let mut j = journal_mut();
    let now = j.ahead_asked.max(since);
    let buckets = j.dirty.split_off(&since.saturating_add(1));
    // (The control lock before the shards, as everywhere.)
    let held = ReadSet::lock(u64::MAX);
    (now, dirty_from(buckets, |page| held.get(page), since))
}

/// The pure part of [`dirty_pages`]: buckets later than `since`, with the
/// journal's last writes to tell stale entries from current ones.
fn dirty_from(buckets: BTreeMap<u64, Vec<(usize, u16)>>, written: impl Fn(usize) -> Option<u64>, since: u64) -> Vec<(usize, u16)> {
    let mut pages: BTreeMap<usize, u16> = BTreeMap::new();
    for (_, entries) in buckets {
        for (page, parts) in entries {
            // A rewrite moved the page to a newer bucket; this one is stale.
            if written(page).is_some_and(|at| at > since) {
                *pages.entry(page).or_insert(0) |= parts;
            }
        }
    }
    pages.into_iter().collect()
}

/// How [`writes`] answered: from the submission's asking (the journal),
/// the memo of an earlier asking, the blocks' bits, the kernel's write
/// watch, the guards, or not at all.
#[derive(Clone, Copy)]
enum Answer {
    Ahead = 0,
    Memo = 1,
    Bits = 2,
    Kernel = 3,
    Guards = 4,
    Not = 5,
}

thread_local! {
    static ASK_KIND: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static ASK_EMPTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The ranges this thread asked about since the frame in `.0` began.
    static ASKED_IN_FRAME: std::cell::RefCell<(u64, std::collections::HashSet<(usize, usize)>)> =
        std::cell::RefCell::new((0, std::collections::HashSet::new()));
}

fn answered(how: Answer) {
    ASK_KIND.with(|k| k.set(how as u8));
}

/// Since the last frame-rate line, of [`writes`] on all threads, by
/// [`Answer`]: askings, nanoseconds (all of the call, the reading of the
/// journal's pages among it), and the pages handed back. Then: askings that
/// found nothing new written by the kernel or the guards, askings of a range
/// this thread had asked about already in the same frame, and the
/// nanoseconds of reading the journal's pages ([`ReadSet::range`]) in all.
pub(crate) static ASK_BY: [[std::sync::atomic::AtomicU64; 3]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 6];
pub(crate) static ASK_MORE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    ASK_KIND.with(|k| k.set(Answer::Ahead as u8));
    ASK_EMPTY.with(|e| e.set(false));
    let answer = writes_by(start, end, guarded);
    let ns = began.elapsed().as_nanos() as u64;
    let kind = usize::from(ASK_KIND.with(|k| k.get()));
    ASK_BY[kind][0].fetch_add(1, Relaxed);
    ASK_BY[kind][1].fetch_add(ns, Relaxed);
    ASK_BY[kind][2].fetch_add(answer.as_ref().map_or(0, |a| a.1.len() as u64), Relaxed);
    if ASK_EMPTY.with(|e| e.get()) {
        ASK_MORE[0].fetch_add(1, Relaxed);
    }
    let frame = crate::frame::current();
    let again = ASKED_IN_FRAME.with_borrow_mut(|(at, seen)| {
        if *at != frame {
            *at = frame;
            seen.clear();
        }
        !seen.insert((start, end))
    });
    if again {
        ASK_MORE[1].fetch_add(1, Relaxed);
    }
    answer
}

fn writes_by(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    // Guarding asks Windows about the pages and protects them: a lazy view
    // is none to it yet. (Not so a view in the books alone, which is
    // guarded there: [`use_soft_views`].)
    if guarded && soft().is_none() {
        materialize(start, end.saturating_sub(start));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let of = || -> Vec<(usize, u64)> {
        let reading = std::time::Instant::now();
        let pages = ReadSet::range_of(first, last).range(first, last);
        ASK_MORE[2].fetch_add(reading.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        pages
    };
    // Asked ahead with the submission's other ranges: the journal has it.
    let ahead = || {
        let (covered, number) = {
            let j = journal();
            (j.covers(first, last), j.ahead_asked)
        };
        covered.then(|| (number, of()))
    };
    if let Some(known) = ahead() {
        if guarded {
            INSIDE[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        answered(Answer::Ahead);
        return Some(known);
    }
    // xseriesrecomp: asked already by this submission, and nothing of ours
    // written since.
    let memoed = {
        let j = journal();
        let memoed = j.kept && memo_on();
        let hit = if memoed
            && let Some((&a, &(b, asked))) = j.memo.range(..=first).next_back()
            && a <= first
            && last <= b
        {
            Some(asked)
        } else {
            None
        };
        drop(j);
        if let Some(asked) = hit {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WatchMemo, 1);
            answered(Answer::Memo);
            return Some((asked, of()));
        }
        memoed
    };
    // Read-only by our hand since an asking (`VICTORY_ADAPTIVE`): nothing
    // written there that the journal does not hold.
    if crate::adapt::on() && crate::adapt::quiet_blocks(first, last) {
        answered(Answer::Bits);
        return Some((next_asking(), of()));
    }
    // `VICTORY_ADAPTIVE`: what is not known by its bits was asked with the
    // submission's ranges.
    if crate::adapt::on() && crate::adapt::any_armed(first, last) && partly_known_covered(first, last, guarded) {
        answered(Answer::Bits);
        return Some((next_asking(), of()));
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        INSIDE[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        answered(Answer::Bits);
        return Some((next_asking(), of()));
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    if let Some(known) = ahead() {
        answered(Answer::Ahead);
        return Some(known);
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand: the kernel would refuse.)
    let refused = guarded && light() && PROTECTED.any(first, last);
    if guarded {
        INSIDE[usize::from(refused)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    answered(Answer::Kernel);
    let pages = match if refused { None } else { at_site(4, || kernel_written(first, last)) } {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            answered(Answer::Guards);
            if !guarded {
                answered(Answer::Not);
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let census = crate::access::on().then(std::time::Instant::now);
            let adapt_began = crate::adapt::clock();
            let written = guard(first * PAGE, last * PAGE).map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            crate::adapt::timed(crate::adapt::Part::GuardAsk, adapt_began);
            if let (Some(census), Some(_)) = (census, &written) {
                use crate::access::census::{Looked, count};
                count(Looked::Guarded, first * PAGE, (last - first) * PAGE, census.elapsed().as_micros() as u64);
            }
            if let Some(w) = &written {
                WHOLE_FROM[3].fetch_add(w.len() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        ASK_EMPTY.with(|e| e.set(true));
        return Some((next_asking(), of()));
    }
    // The dry run counts what its own write watch actually saw, not what a
    // journal answer repeated from an earlier asking.
    for &(page, _) in &pages {
        crate::host::lazy_land::dry_written(page * PAGE, PAGE);
    }
    let answer = {
        let (now, entries) = note_all(&pages);
        if dirty_index_on() || (memoed && !refused) {
            let mut j = journal_mut();
            j.bucket(now, entries);
            // xseriesrecomp: only a kernel answer is remembered; guards answer again.
            if memoed && !refused {
                if j.memo.len() >= 4096 {
                    j.memo.clear();
                }
                j.memo.insert(first, (last, now));
            }
        }
        (now, of())
    };
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(answer)
}

/// Whether nothing of `[start, end)` was written that a copy with the notes
/// `copied` (the asking after which each page from page `base` on was taken)
/// and `ranged` (the asking after which a range that holds this one was
/// taken whole, or 0) does not hold, as [`writes`] would answer with nothing
/// asked: the submission's asking covers the range, or its blocks are known
/// by their bits. `false` if something would have to be asked.
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The bits first, then the journal, as in `writes`.
    let known = published(start, end) || (crate::adapt::on() && crate::adapt::quiet_blocks(first, last));
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    if !known && !journal().covers(first, last) && !(crate::adapt::on() && crate::adapt::any_armed(first, last) && partly_known_covered(first, last, true)) {
        return false;
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    (ranged != 0 || taken.iter().all(|&at| at != 0))
        && ReadSet::range_of(first, last).all(first, last, |page, write| write <= taken[page - first].max(ranged))
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        for (page, write) in pages {
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write) || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        // Of a page taken before, the parts written since, where they are
        // known (`VICTORY_TAKE_PARTS=0`: the page). With
        // `VICTORY_WATCH_EXACT_PARTS` a page seen for the first time is
        // narrowed too: its mirror starts as zeros, so leaving an unwritten
        // part out only defers finding it to the first write of that part.
        let parts = if exact_parts() || crate::toggled!("VICTORY_TAKE_PARTS") {
            parts_written(&new)
        } else {
            vec![WHOLE; new.len()]
        };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &parts) in new.iter().zip(&parts) {
            let mut parts = if last == 0 && !exact_parts() { WHOLE } else { parts };
            if exact_parts() {
                EXACT_PARTS[usize::from(parts == WHOLE)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            while parts != 0 {
                let first = parts.trailing_zeros() as usize;
                let past = first + (!(parts >> first)).trailing_zeros() as usize;
                parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                let (start, end) = ((page * PAGE + first * KERNEL_PAGE).max(from), (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to));
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, last)) if *last == start => *last = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
pub(crate) const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`VICTORY_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn set(&self, block: usize) {
        self.swap_on(block);
    }

    /// Sets it; whether it was set already (so too of a block outside the
    /// address space, which has no bit).
    fn swap_on(&self, block: usize) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return true;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        let bit = 1 << (block % 64);
        let was = self.piece(word).is_none_or(|piece| piece[word % Bits::WORDS].fetch_or(bit, SeqCst) & bit != 0);
        if !was {
            bump(block);
        }
        was
    }

    /// Sixty-four of them.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Whether it was set, and is no more.
    fn take(&self, block: usize) -> bool {
        let taken = self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            self.piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
        };
        if taken {
            bump(block);
        }
        taken
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            let bit = 1u64 << (block % 64);
            if piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0 {
                bump(block);
            }
        }
    }

    /// Clears those of `[first, last)`.
    fn clear_all(&self, first: usize, last: usize) {
        // (No bit past the address space's end.)
        let last = last.min(Bits::PIECES * Bits::WORDS * 64);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    let was = piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst) & mask;
                    if was != 0 {
                        for at in block..until {
                            if was >> (at - block) & 1 != 0 {
                                bump(at);
                            }
                        }
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    /// (The runtime asks [`all_either`].)
    #[cfg(test)]
    fn all(&self, first: usize, last: usize) -> bool {
        all_either(self, self, first, last)
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`Guards::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
static PUBLISHED: Bits = Bits::new();

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
static PROTECTED: Bits = Bits::new();

/// `VICTORY_LAND_LAZY=2`: blocks made `PAGE_NOACCESS` while a card piece waits
/// for a title access. Set under the guards' lock ahead of the protection so
/// the handler can tell a lazy fault from an ordinary write fault without
/// taking that lock. Not a subset of [`PROTECTED`]: a fault on one of these
/// fetches a piece; it does not open the block as written.
static LAZY: Bits = Bits::new();

/// The blocks the title's bytes were put in beside their guards
/// ([`put_beside`]) and that no asking has told as written since. Such a
/// block is as it was else: read-only, clean, and an asking that finds its
/// bit here takes the bit and tells it as written.
///
/// The bit is set when the bytes are in, at every view of the page, and
/// [`PUBLISHED`]'s is cleared after that. So an asking either finds the bit
/// or came before the title's thread went on from its write; and who takes
/// the bit reads the bytes after.
///
/// A write fault that opens a block without the guards' lock
/// ([`open_unlocked`]) sets it as well, for the block and for every other
/// view of its page, before the block can be written: those are told as
/// written by the next asking that finds them, as these are, whatever the
/// guards' notes of them still say. A change of what the address shows
/// ([`title_memory_remapped`], [`title_memory_unmapping`]) forgets the bit:
/// the block is told as written then anyway.
static BESIDE: Bits = Bits::new();

/// The blocks a write fault is opening, or has opened, without the guards'
/// lock ([`open_unlocked`]), until the next holder of the lock has brought
/// the guards' notes of them up to date ([`settle`]); the fault that sets a
/// block's bit owns it, and a fault that finds it set goes the locked way.
/// Such a block is told as written at every asking and left as it is: it is
/// not made read-only, nor noted clean or published, nor counted read-only
/// for another view of its page ([`protect_alias`]).
///
/// Why no write is missed: the fault sets this bit and [`BESIDE`]'s, and
/// clears [`PUBLISHED`]'s, all before the block is writable. Until the notes
/// are settled the guards may still have the block read-only and clean: who
/// relies on those notes under the lock (an asking, [`publish`], a guard of
/// another view) looks at this bit first, and who notes the block published
/// looks at it after, and takes the note back if it is set, as for
/// `BESIDE`. Whoever asks by the bits alone finds `PUBLISHED`'s cleared or
/// `BESIDE`'s set, as for bytes put in beside the guard. The fault is
/// settled under the lock by whoever takes it next, before anything else
/// (`guards`): a write the title makes after the fault, and before it asks
/// for anything to be taken, is in the guards' notes when the asking is.
static OPENING: Bits = Bits::new();

/// The other views of the pages of the blocks in [`OPENING`]: written by way
/// of a view a fault opened, and read-only still. Told as written at every
/// asking, and not noted clean or published, until the fault is settled,
/// which takes their clean notes.
static TOLD: Bits = Bits::new();

/// The blocks in `Guards::aliased`, for a fault that takes no lock: one that
/// finds its block's bit here tells the other views of its page as written,
/// as [`open`] does; one that does not, opens its block alone. The bit is
/// set before [`protect_alias`] looks at [`OPENING`]'s, and a fault sets that
/// before it looks here: of a fault and a guard that counts the block
/// read-only for another view, one sees the other.
static ALIASED: Bits = Bits::new();

/// A block a write fault opened without the guards' lock, when, the other
/// views of its page it told as written ([`TOLD`]), and [`hot`] as the
/// faulting thread found it.
struct Opened {
    block: usize,
    at: std::time::Instant,
    others: Vec<usize>,
    hot: Option<std::time::Duration>,
}

/// Those whose notes are not settled yet ([`settle`]), and how many.
static OPENED: Mutex<Vec<Opened>> = Mutex::new(Vec::new());
static TO_SETTLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a write fault opens a guarded block without the guards' lock
/// (`VICTORY_FAULT_UNLOCKED=1`; off unless asked for, or flipped while the
/// title runs by `VICTORY_AB`).
///
/// Under the lock the title's threads waited for it more than they did
/// anything else in a fault: of 281 ms in the handler in 14 frames of play
/// (2,729 faults), 252 ms were waits for the guards' lock, up to 5 ms at a
/// time, most of them behind other faults that were waiting too, the rest
/// behind refreshes guarding; the faults themselves took 8 microseconds at
/// the median (timeline tl.190; tl.130 and tl2's tl.185 the same). Here the
/// fault changes the protection and the bits itself, and the guards' notes
/// of the block are brought up to date by the next holder of the lock
/// ([`settle`]); [`OPENING`] says why that misses nothing. A fault on a
/// block another thread is opening waits for that one (100 microseconds at
/// most), and one with every view of its page to open
/// (`VICTORY_OPEN_ONE_VIEW=0`) goes the locked way.
fn unlocked() -> bool {
    #[cfg(test)]
    if UNLOCKED_IN_TEST.get() {
        return true;
    }
    crate::asked_for!("VICTORY_FAULT_UNLOCKED")
}

#[cfg(test)]
thread_local! {
    /// [`unlocked`], for this thread's faults.
    static UNLOCKED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics, since the last line: write faults opened under the lock,
/// nanoseconds waiting for it, nanoseconds holding it; opened without it,
/// nanoseconds of that; and those that went the locked way after all.
#[cfg(feature = "diagnostics")]
static FAULTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether a write fault waiting for another thread's opening of its block
/// asks about the protection at a few spaced moments (`VICTORY_FAULT_WAIT_SPACED`;
/// on unless `0`, read once) instead of between every 64 spins. Asked or
/// not, the wait ends when the block is writable or after 100 microseconds,
/// as before; a write made again on a block still read-only faults again.
fn fault_wait_spaced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FAULT_WAIT_SPACED").is_none_or(|v| v != "0"))
}

/// Opens guarded block `block` for a write fault without the guards' lock
/// ([`unlocked`]); whether it is writable now. `false`: the caller opens it
/// under the lock, as before, with nothing changed here but what that does
/// again (another thread is opening it, every view is to be opened, or its
/// protection could not be changed).
fn open_unlocked(block: usize) -> bool {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    if OPENING.swap_on(block) {
        return false;
    }
    // (Looked at after the bit above is set: see `ALIASED`.)
    let others: Vec<usize> = if ALIASED.any(block, block + 1) {
        if !open_one_view() {
            // Nothing done yet: as if the bit had never been set.
            OPENING.clear(block);
            return false;
        }
        crate::inplace::pages_of(block * BLOCK).into_iter().map(|page| page / BLOCK).filter(|&other| other != block).collect()
    } else {
        Vec::new()
    };
    // All told as written before the first can be.
    for &other in &others {
        TOLD.set(other);
        BESIDE.set(other);
    }
    BESIDE.set(block);
    for &other in &others {
        PUBLISHED.clear(other);
    }
    PUBLISHED.clear(block);
    put_count(block).store(0, Relaxed);
    let at = std::time::Instant::now();
    let mut old = 0;
    // SAFETY: a block we made read-only.
    let mut done = unsafe { vprotect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old, Why::FaultOpen) } != 0;
    if done && !matches!(old, PAGE_READONLY | PAGE_READWRITE) {
        // Not what we left there (as in `unguard`): other memory's, which
        // keeps its protection.
        // SAFETY: as above.
        unsafe { vprotect((block * BLOCK) as *const _, BLOCK, old, &mut old, Why::Undo) };
        done = false;
    }
    #[cfg(feature = "diagnostics")]
    let told = others.len();
    // After the protection: who settles it may let the block be guarded again.
    {
        let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        opened.push(Opened { block, at, others, hot: hot() });
        TO_SETTLE.store(opened.len(), SeqCst);
    }
    #[cfg(feature = "diagnostics")]
    {
        tally(8, at.elapsed().as_nanos() as u64);
        if done {
            let ns = began.elapsed().as_nanos() as u64;
            FAULTS[3].fetch_add(1, Relaxed);
            FAULTS[4].fetch_add(ns, Relaxed);
            crate::faultbook::note(crate::faultbook::What::Unlocked, block, told, ns);
        }
    }
    if done {
        crate::adapt::view_faulted(block, crate::adapt::timing().then_some(at));
    }
    done
}

/// Brings into the guards' notes the blocks faults opened without their lock
/// ([`open_unlocked`]): as [`open`] and [`unguard`] do for a block a write
/// fault opened, but for the protection, which is changed already. Done by
/// whoever takes the lock, before anything else ([`guards`]).
fn settle(g: &mut Guards) {
    use std::sync::atomic::Ordering::SeqCst;
    if TO_SETTLE.load(SeqCst) == 0 {
        return;
    }
    let opened = {
        let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        TO_SETTLE.store(0, SeqCst);
        std::mem::take(&mut *opened)
    };
    for Opened { block, at, mut others, hot } in opened {
        if g.aliased.contains(block) {
            if others.is_empty() {
                // Guarded with its other views after the fault looked: they
                // were not clean then (one is made so only with every other
                // view read-only and none being opened), and are not now.
                others = crate::inplace::pages_of(block * BLOCK)
                    .into_iter()
                    .map(|page| page / BLOCK)
                    .filter(|&other| other != block)
                    .collect();
            }
            g.unalias(block);
        }
        for &other in &others {
            g.clean.remove(other);
            PUBLISHED.clear(other);
        }
        if g.protected.remove(block) {
            g.clean.remove(block);
            PUBLISHED.clear(block);
            PROTECTED.clear(block);
        }
        g.opened_at(block, at, hot);
        // (Another fault may have told the same views: they are not clean
        // now, and its own block keeps them so, `protect_alias`.)
        for &other in &others {
            TOLD.clear(other);
        }
        OPENING.clear(block);
    }
}

/// Whether a block of `[first, last)` is being opened by a fault without the
/// guards' lock, or is another view of such a block's page, and the guards'
/// notes of it are not settled yet.
fn unsettled(first: usize, last: usize) -> bool {
    OPENING.any(first, last) || TOLD.any(first, last)
}

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping.
    Cannot,
}

/// Whether a block of `[at, at + len)` is (or is about to be) read-only by
/// our hand. `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK, (at.saturating_add(len) - 1) / BLOCK + 1)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page: it is given what to add to an address of the block (as by
/// `wrapping_add`). `weight`: how much of the block's share it is.
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    use std::sync::atomic::Ordering::Relaxed;
    // (Being opened by a fault that took no lock: guarded no more.)
    if !light() || !view_guard() || !PROTECTED.any(block, block + 1) || OPENING.any(block, block + 1) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    // No mapping changes until all is told: a view of the page that came
    // after the look at them would not be.
    let Some(_reading) = title_memory_reading_now() else {
        return Beside::Cannot;
    };
    let Some((page, shown)) = crate::inplace::beside_page(block * BLOCK) else {
        return Beside::Cannot;
    };
    put(page.wrapping_sub(block * BLOCK));
    count.fetch_add(weight, Relaxed);
    for view in shown.iter().filter(|&&view| view != 0) {
        BESIDE.set(view / BLOCK);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        PUBLISHED.clear(view / BLOCK);
    }
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// The title is about to write block by block around `at`: as by a fault.
pub(crate) fn opened_for_writing(at: usize) {
    let mut g = guards();
    if open(&mut g, at, at + 1) != 0 {
        g.opened(at / BLOCK);
    }
}

/// An asking made blocks of `pages` clean and noted them in the journal.
fn publish(pages: &[usize]) {
    let g = guards();
    for &page in pages {
        if (g.clean.contains(page) || g.held.contains(page)) && !unsettled(page, page + 1) {
            PUBLISHED.set(page);
            // (Put there since, or opened by a fault since: whoever did
            // clears the bit after this is set, or its own bit is found
            // here.)
            if BESIDE.any(page, page + 1) || unsettled(page, page + 1) {
                PUBLISHED.clear(page);
            }
        }
    }
}

/// Whether placeholders are known for what they are (`VICTORY_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` lies in a placeholder: a reservation in which pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again.
pub fn title_memory_allocated(at: usize, len: usize) {
    if len != 0 {
        crate::adapt::forget(at, len);
    }
    if len == 0 || !known_holes() {
        return;
    }
    let mut g = guards();
    let blocks: Vec<usize> = g.held.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).collect();
    for block in blocks {
        g.held.remove(block);
        PUBLISHED.clear(block);
    }
}

/// Once a frame: a hundredth of the known holes are looked at, in case one
/// was filled with nobody telling ([`title_memory_allocated`],
/// [`title_memory_remapped`]), which no title we know does.
pub(crate) fn look_at_holes() {
    const PARTS: usize = 100;
    if !known_holes() {
        return;
    }
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let blocks: Vec<usize> = {
        let g = guards();
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.held.range(from..).take(g.held.len() / PARTS + 1).collect();
        FROM.store(part.last().map_or(0, |b| b + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    let mut until = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
        }
        if block >= until {
            // (Or unmapped memory was mapped since the part was taken: told
            // already, and forgotten.)
            let mut g = guards();
            if g.held.remove(block) {
                PUBLISHED.clear(block);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        address = format_args!("{:#x}", block * BLOCK),
                        "a placeholder of the title's was filled with nobody telling (VICTORY_KNOWN_HOLES=0 asks every time)"
                    );
                });
            }
        }
    }
}

/// Whether a block of `[start, end)` is view memory read-only by our hand:
/// the kernel keeps no written pages of it and would refuse an asking.
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
fn published(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (In this order: who puts something in beside a guard sets the one bit,
    // then clears the other, which an asking that is publishing the block may
    // just be setting.)
    // A lazily guarded block (`VICTORY_LAND_LAZY=2`/`3`, [`LAZY`]) is known
    // too: it is no-access, so nothing writes it before the fault that
    // fetches its piece, and that fetch puts its protection back
    // ([`lazy_release`]) before the bit goes and the block is told written.
    // Asking about it was refused by the kernel and walked block by block.
    light() && all_either(&PUBLISHED, &LAZY, first, last) && !BESIDE.any(first, last)
}

/// Whether every block of `[first, last)` has its bit in `a` or in `b`
/// (not so of none).
fn all_either(a: &Bits, b: &Bits, first: usize, last: usize) -> bool {
    if first >= last {
        return false;
    }
    (first / 64..last.div_ceil(64)).all(|word| {
        let want = in_word(word * 64, first, last);
        (a.word(word) | b.word(word)) & want == want
    })
}

/// Whether every block of `[first, last)` is clean or lazily guarded: what
/// an asking would find nothing written in ([`written_blocks`] counts a lazy
/// block as known).
fn clean_or_lazy(g: &Guards, first: usize, last: usize) -> bool {
    first < last
        && (first / 64..last.div_ceil(64)).all(|word| {
            let want = in_word(word * 64, first, last);
            (g.clean.word(word) | LAZY.word(word)) & want == want
        })
}

/// Whether a block of `[at, at + len)` is lazily guarded now
/// ([`lazy_guard_why`]): a plain read of it would fault.
pub(crate) fn lazy_any(at: usize, len: usize) -> bool {
    len != 0 && LAZY.any(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK))
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The guards' lock, the wait for it counted.
fn guards_timed() -> std::sync::MutexGuard<'static, Guards> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = guards();
    #[cfg(feature = "diagnostics")]
    tally(7, started.elapsed().as_nanos() as u64);
    g
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is.
struct Blocks(BTreeMap<usize, Box<[u64; Blocks::WORDS]>>);

impl Blocks {
    /// The words of 4 GiB.
    const WORDS: usize = 1 << 10;
    const IN_PIECE: usize = Blocks::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(BTreeMap::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.get(&(word / Blocks::WORDS)).map_or(0, |piece| piece[word % Blocks::WORDS])
    }

    fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    fn insert(&mut self, block: usize) -> bool {
        let piece = self.0.entry(block / Blocks::IN_PIECE).or_insert_with(|| Box::new([0; Blocks::WORDS]));
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word |= 1 << (block % 64);
        was != *word
    }

    /// Whether it was there.
    fn remove(&mut self, block: usize) -> bool {
        let Some(piece) = self.0.get_mut(&(block / Blocks::IN_PIECE)) else {
            return false;
        };
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word &= !(1 << (block % 64));
        was != *word
    }

    fn insert_all(&mut self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Those of `range`, in order.
    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.range(first / Blocks::IN_PIECE..=last / Blocks::IN_PIECE).flat_map(move |(&piece, words)| {
            let base = piece * Blocks::IN_PIECE;
            let from = first.max(base) - base;
            let to = last.min(base + Blocks::IN_PIECE).saturating_sub(base);
            let words = if from < to { &words[from / 64..to.div_ceil(64)] } else { &[][..] };
            words.iter().enumerate().flat_map(move |(k, &bits)| {
                let at = (from / 64 + k) * 64;
                BitsOf(bits & in_word(at, from, to)).map(move |bit| base + at + bit)
            })
        })
    }

    fn len(&self) -> usize {
        self.0.values().flat_map(|piece| piece.iter()).map(|word| word.count_ones() as usize).sum()
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`VICTORY_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
fn open_one_view() -> bool {
    crate::toggled!("VICTORY_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`VICTORY_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("VICTORY_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("VICTORY_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
    /// [`hot`], for this thread's faults.
    static HOT_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// How long a block the title writes again and again is left open
/// (`VICTORY_GUARD_HOT=<milliseconds>`; off unless given, 50 when only
/// `VICTORY_AB` names it, which turns it on and off): a block that a write
/// fault opens within that time after its last rest ended rests that long.
///
/// Nearly every block a frame makes read-only is written again and faults:
/// 321 to 1,017 blocks made read-only and 323 to 331 guard faults a frame
/// in play (logs coolfox-20261126-155824 and -172435), each fault a change
/// of protection on a title thread and each guarding one on ours, with the
/// guards' lock held. A block that rests counts as written at every asking,
/// as for [`rest`], so nothing is missed: it is copied at each refresh that
/// takes it while it rests, with no fault and no change of protection.
fn hot() -> Option<std::time::Duration> {
    #[cfg(test)]
    {
        let keep = HOT_IN_TEST.get();
        (!keep.is_zero()).then_some(keep)
    }
    #[cfg(not(test))]
    {
        static HOT: std::sync::OnceLock<(std::time::Duration, Option<u32>)> = std::sync::OnceLock::new();
        let &(keep, _bit) = HOT.get_or_init(|| {
            let ms = std::env::var("VICTORY_GUARD_HOT").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|ms| *ms > 0.0);
            #[cfg(feature = "diagnostics")]
            let bit = crate::ab::bit("VICTORY_GUARD_HOT");
            #[cfg(not(feature = "diagnostics"))]
            let bit = None;
            let ms = ms.or(bit.map(|_| 50.0)).unwrap_or(0.0);
            (std::time::Duration::from_secs_f64(ms.min(1e6) / 1000.0), bit)
        });
        #[cfg(feature = "diagnostics")]
        if _bit.is_some_and(|bit| !crate::ab::on(bit)) {
            return None;
        }
        (!keep.is_zero()).then_some(keep)
    }
}

/// Since the last frame line: calls of `VirtualProtect` made for guarding
/// and opening, their nanoseconds, write faults the handler took, and its
/// nanoseconds (all threads; in every build).
pub(crate) static PROTECTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Why a protection changes ([`vprotect`]): a block guarded (made
/// read-only after a copy took it), another view of a guarded page guarded
/// with it, a block opened for a write fault of the title's, a block opened
/// for a write of ours or the kernel's or a change of the mapping, a lazy
/// guard made (no access), a lazy guard released, a change undone (the old
/// protection was not ours).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    Guard = 0,
    Alias = 1,
    FaultOpen = 2,
    OursOpen = 3,
    Lazy = 4,
    LazyRelease = 5,
    Undo = 6,
    AdaptArm = 7,
    AdaptOpen = 8,
}

impl Why {
    pub(crate) const COUNT: usize = 9;
    pub(crate) const NAMES: [&'static str; Why::COUNT] =
        ["guarding after a copy", "other views guarded with them", "opening for write faults (the title's, or our safe copies')", "opening for our or the kernel's writes and mapping changes", "lazy guards made", "lazy guards released", "undoing a change that was not ours", "quiet write-watched blocks made read-only (VICTORY_ADAPTIVE)", "write-watched blocks opened (VICTORY_ADAPTIVE)"];
}

thread_local! {
    /// Set while this thread is in the write-fault handler: what it opens is
    /// [`Why::FaultOpen`].
    static IN_FAULT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Since the last frame line, by [`Why`]: calls, nanoseconds, 64 KiB blocks,
/// and calls that found the protection asked for there already; by the
/// blocks of a call (1, 2-3, 4-15, 16 or more): calls.
pub(crate) static PROTECT_WHY: [[std::sync::atomic::AtomicU64; 4]; Why::COUNT] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; Why::COUNT];
pub(crate) static PROTECT_SIZES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The size class of a call of `blocks` blocks in [`PROTECT_SIZES`].
fn size_class(blocks: usize) -> usize {
    match blocks {
        0 | 1 => 0,
        2..=3 => 1,
        4..=15 => 2,
        _ => 3,
    }
}

/// `VirtualProtect`, counted and timed ([`PROTECTS`], [`PROTECT_WHY`]).
///
/// # Safety
/// As `VirtualProtect`.
pub(crate) unsafe fn vprotect(at: *const std::ffi::c_void, len: usize, prot: u32, old: &mut u32, why: Why) -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    let started = std::time::Instant::now();
    // SAFETY: the caller's.
    let done = unsafe { windows_sys::Win32::System::Memory::VirtualProtect(at, len, prot, old) };
    let ns = started.elapsed().as_nanos() as u64;
    PROTECTS[0].fetch_add(1, Relaxed);
    PROTECTS[1].fetch_add(ns, Relaxed);
    let why = if why == Why::OursOpen && IN_FAULT.with(|f| f.get()) { Why::FaultOpen } else { why };
    let counts = &PROTECT_WHY[why as usize];
    counts[0].fetch_add(1, Relaxed);
    counts[1].fetch_add(ns, Relaxed);
    counts[2].fetch_add(len.div_ceil(BLOCK) as u64, Relaxed);
    if done != 0 && *old == prot {
        counts[3].fetch_add(1, Relaxed);
    }
    PROTECT_SIZES[size_class(len.div_ceil(BLOCK))].fetch_add(1, Relaxed);
    done
}

/// Whether the guards of all the copies a flush refreshes are asked in one
/// pass before the copies are handed to threads (`VICTORY_GUARD_BATCH=1`; off
/// unless exactly `1`, read once).
///
/// One asking of the guards ([`guard`]) takes the guards' lock (several
/// times), counts the range's clean blocks, and for the blocks the title
/// wrote since last time makes each run of them read-only with a
/// `VirtualProtect` (which flushes the TLBs of every thread that ran in the
/// process) and looks up the other views of their pages
/// ([`cover`]), giving the lock up between runs so the title's faults can go
/// on. Done by every update on its own thread that is some 130 microseconds
/// an asking, 140 askings a frame, and the threads wait for each other's
/// calls. With the switch a flush ([`ask_guards_flush`], after
/// [`ask_flush`]) does all of it in one pass on the submitting thread: the
/// ranges that are view memory the guards hold are sorted and merged, the
/// lock is taken once (given up every [`BATCH_RUNS`] runs, so that the
/// title's faults are not held up for long), blocks that are neighbours and
/// get the same protection are one call, and the answers go in the journal
/// as the kernel's do, so no update of the flush asks the guards again.
///
/// What changes: as with `VICTORY_ASK_FLUSH`, a write by the title's other
/// threads between this asking and an update's copy is seen by the next
/// asking (the fault opens the block, which then is not clean). The
/// submitting thread does the calls the threads did side by side, so a flush
/// of many written blocks waits longer for the pass, and the title's
/// faults may wait for the lock a little longer.
pub(crate) fn guard_batch_on() -> bool {
    crate::asked_for!("VICTORY_GUARD_BATCH")
}

/// Runs of blocks made read-only in one hold of the lock by a batch.
const BATCH_RUNS: usize = 128;

/// Whether a flush's batched asking of the guards ([`ask_guards_flush`]) also
/// takes the ranges whose first block is open view memory
/// (`VICTORY_GUARD_BATCH_OPEN=1`; off unless exactly `1`, read once; needs
/// `VICTORY_GUARD_BATCH=1`).
///
/// The batch took a range only if its first block was read-only by our hand
/// or noted absent. A range whose first block the title wrote since (a fault
/// opened it, and nobody has guarded it again) was left to the update of its
/// copy, which asked the guards by itself on a helper thread
/// ([`guard`]): the ranges with something to copy, 73 to 196 askings a frame
/// at 140-180 microseconds each, waiting behind each other for the guards'
/// lock (139 to 193 waits, 15 to 42 ms a frame of all threads' time, and
/// 152 ms of asking inside updates in a frame that took 222 ms to prepare).
/// With the switch the batch asks `guard`'s own question of such a range (is
/// it view memory, [`is_view`]), takes it in the same pass with the others,
/// and the updates answer from the journal.
///
/// What it does not change: what an asking of the guards answers and does
/// ([`written_blocks`], [`protect_written`], the notes in the journal) is
/// the same code `guard` runs for the range; only the thread and the moment
/// differ, and a write after the batch is seen by the next asking as with
/// `VICTORY_GUARD_BATCH`. A range that is not view memory is left as before.
/// How a picture could break: as `VICTORY_GUARD_BATCH`'s own.
pub(crate) fn guard_batch_open() -> bool {
    #[cfg(test)]
    if BATCH_OPEN_IN_TEST.get() {
        return true;
    }
    crate::asked_for!("VICTORY_GUARD_BATCH_OPEN")
}

#[cfg(test)]
thread_local! {
    /// [`guard_batch_open`], for this thread's calls.
    static BATCH_OPEN_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether blocks the title writes at every refresh are left open
/// (`VICTORY_GUARD_LAZY=1`; off unless exactly `1`, read once).
///
/// A block that is read-only, written (fault), taken and made read-only
/// again every frame costs a protect, a fault (the handler, the lock or its
/// settling) and an unprotect each time: memory the title writes every frame
/// gains nothing from it. With the switch a block found written at each of
/// the last [`LAZY_AFTER`] frames' askings is not made read-only again after
/// it is read: it is told as written at every asking (copied each time, what
/// goes up to the card is what the compare finds changed) for the next
/// [`LAZY_FRAMES`] frames, then guarded and watched again. Never a write
/// lost: an open block is reported written whatever happened to it.
///
/// What it costs: each such block (64 KiB) is copied by every copy that
/// holds it at every refresh, written or not, for those frames. At most
/// [`LAZY_MOST`] blocks are watched for it: 256 MiB a refresh of a copy
/// holding them all, in the worst case; the blocks the title writes every
/// frame anyway cost nothing more than the copy it asks for.
pub(crate) fn guard_lazy_on() -> bool {
    crate::asked_for!("VICTORY_GUARD_LAZY")
}

/// Why [`lazy_guard_why`] left a range alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GuardRefused {
    /// A held piece guards a block of it already.
    Held,
    /// The ordinary guards hold a block read-only (view memory), and taking
    /// it was not asked for, or it is not clean, or other views show it.
    Guarded,
    /// A block is known uncommitted.
    Absent,
    /// The kernel is writing a block, or the runtime is changing it.
    LeftAlone,
    /// Not committed, or a protection other than read-write or read-only.
    NotCommitted,
    /// The system refused the protection.
    Protect,
}

/// Makes the 64 KiB blocks that hold `[at, at + len)` `PAGE_NOACCESS` for
/// a held piece (`VICTORY_LAND_LAZY=2`, `VICTORY_GPU_RESIDENT`). The first
/// access to one of them fetches the piece whose bytes it holds
/// ([`crate::host::fetch_lazy`]), puts the protection back and goes on with
/// the instruction. Blocks the ordinary guards hold (unless asked, below),
/// blocks the kernel is changing, and pages that are not committed are left
/// alone: the caller fetches those pieces now instead. On a refusal every
/// protection made here is put back, and the reason is given. The caller
/// checks the switches and installs the handler.
///
/// `take_guarded` (`VICTORY_GPU_RESIDENT=2`): a block the ordinary guards
/// hold read-only and clean, with no other view made read-only for it, is
/// made no-access too. It stays theirs: the release gives read-only back
/// and the block is as clean as it was; a write before the release faults
/// here first and comes back as their write fault after it. Opening it
/// meanwhile ([`unguard`]) leaves the no-access and makes the release
/// give read-write instead. `any_guarded` (the other views of a taken
/// block, and the block itself when those are taken too): any read-only
/// block of the guards, clean or not, other views made read-only or not;
/// its release gives read-only back and leaves their notes as they were.
pub(crate) fn lazy_guard_why(at: usize, len: usize, take_guarded: bool, any_guarded: bool) -> Result<(), GuardRefused> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    // A held piece's protection, not ours (`VICTORY_ADAPTIVE`).
    crate::adapt::release(at, len, crate::adapt::Who::Card);
    let mut g = guards();
    let mut made = Vec::new();
    let mut refused = None;
    let mut block = first;
    let takes = |g: &Guards, b: usize| {
        !OPENING.any(b, b + 1) && (any_guarded || (take_guarded && g.clean.contains(b) && !g.aliased.contains(b)))
    };
    'blocks: while block < last {
        let why = if g.lazy.contains(block) {
            Some(GuardRefused::Held)
        } else if g.protected.contains(block) && !takes(&g, block) {
            Some(GuardRefused::Guarded)
        } else if g.absent.contains(block) {
            Some(GuardRefused::Absent)
        } else if g.left_alone(block) {
            Some(GuardRefused::LeftAlone)
        } else {
            None
        };
        if why.is_some() {
            refused = why;
            break;
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: an address and an out pointer of the right size.
        let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT || !matches!(info.Protect, PAGE_READWRITE | PAGE_READONLY) {
            refused = Some(GuardRefused::NotCommitted);
            break;
        }
        // A guarded block alone: its old protection is the guard's.
        if g.protected.contains(block) && info.Protect != PAGE_READONLY {
            refused = Some(GuardRefused::Guarded);
            break;
        }
        // The blocks the query's region holds from here (one protection, one
        // allocation) are changed in one call; a guarded block alone.
        let mut run = if g.protected.contains(block) { 1 } else { (info.RegionSize / BLOCK).clamp(1, last - block) };
        for extra in 1..run {
            let b = block + extra;
            if g.lazy.contains(b) || g.protected.contains(b) || g.absent.contains(b) || g.left_alone(b) {
                run = extra;
                break;
            }
        }
        // Ahead of the protection: a fault between the two still finds the
        // bit and waits for the fetch instead of opening the block.
        for b in block..block + run {
            LAZY.set(b);
        }
        let mut old = 0;
        // SAFETY: a committed view of the title's; only its protection
        // changes, and the handler takes the fault.
        if unsafe { vprotect((block * BLOCK) as *const _, run * BLOCK, PAGE_NOACCESS, &mut old, Why::Lazy) } == 0 {
            for b in block..block + run {
                LAZY.clear(b);
            }
            if run == 1 {
                refused = Some(GuardRefused::Protect);
                break;
            }
            // A run the system refused whole: block by block.
            run = 1;
            LAZY.set(block);
            // SAFETY: as above.
            if unsafe { vprotect((block * BLOCK) as *const _, BLOCK, PAGE_NOACCESS, &mut old, Why::Lazy) } == 0 {
                LAZY.clear(block);
                refused = Some(GuardRefused::Protect);
                break 'blocks;
            }
        }
        // (The bit stays until the old protection is back on a failure.)
        for b in block..block + run {
            g.lazy.insert(b);
            g.lazy_old.insert(b, info.Protect);
            made.push(b);
        }
        block += run;
    }
    if made.len() != last - first {
        for block in made {
            g.lazy.remove(block);
            let old = g.lazy_old.remove(&block).unwrap_or(PAGE_READWRITE);
            let mut unused = 0;
            // SAFETY: a block we just made no-access.
            unsafe { vprotect((block * BLOCK) as *const _, BLOCK, old, &mut unused, Why::Undo) };
            LAZY.clear(block);
        }
        return Err(refused.unwrap_or(GuardRefused::Protect));
    }
    Ok(())
}

/// Puts the protection that [`lazy_guard_why`] took back on every lazy block of
/// `[at, at + len)`. Called once the fetched bytes are in our own buffer and
/// before the merge reads title memory. The fetch's claim keeps runtime
/// readers waiting until the merge is done. Never hold the fetch table while
/// changing protection: the table is a leaf lock.
pub(crate) fn lazy_release(at: usize, len: usize) {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    if len == 0 {
        return;
    }
    let mut g = guards();
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut block = first;
    while block < last {
        if !g.lazy.remove(block) {
            block += 1;
            continue;
        }
        let old = g.lazy_old.remove(&block).unwrap_or(PAGE_READWRITE);
        // Blocks that follow, lazy and made with the same protection, go
        // back in one call.
        let mut run = 1;
        while block + run < last && g.lazy.contains(block + run) && g.lazy_old.get(&(block + run)).copied().unwrap_or(PAGE_READWRITE) == old {
            g.lazy.remove(block + run);
            g.lazy_old.remove(&(block + run));
            run += 1;
        }
        let mut unused = 0;
        for b in block..block + run {
            // Not known by its bits once open (`published` took the lazy
            // bit for one): cleared before the protection goes.
            PUBLISHED.clear(b);
        }
        // SAFETY: blocks we made no-access.
        let done = unsafe { vprotect((block * BLOCK) as *const _, run * BLOCK, old, &mut unused, Why::LazyRelease) } != 0;
        if !done && run > 1 {
            for b in block..block + run {
                // SAFETY: as above, one block at a time (a run may have
                // crossed two views).
                unsafe { vprotect((b * BLOCK) as *const _, BLOCK, old, &mut unused, Why::LazyRelease) };
            }
        }
        for b in block..block + run {
            LAZY.clear(b);
        }
        block += run;
    }
}

const LAZY_AFTER: u8 = 4;
const LAZY_FRAMES: u64 = 30;
const LAZY_MOST: usize = 4096;

struct Guards {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    held: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: BTreeSet<usize>,
    /// Blocks (first, past the last) the kernel writes now
    /// ([`kernel_writing`]), and blocks the runtime has unmapped in a change
    /// not yet done ([`title_memory_unmapping`]). Not in the sets above, and
    /// left as they are by [`guard`], which reports them written.
    kernel: Vec<(usize, usize)>,
    changing: Vec<(usize, usize)>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    aliased: Blocks,
    /// Blocks opened by a write fault, when ([`rest`]), and how long they
    /// rest for being written again and again ([`hot`]; zero if not).
    opened: std::collections::HashMap<usize, (std::time::Instant, std::time::Duration), std::hash::BuildHasherDefault<PageHash>>,
    /// With [`guard_lazy_on`]: blocks found written at askings of
    /// consecutive frames: how many frames, the last, and the frame until
    /// which the block is left open (0: it is not).
    heat: BTreeMap<usize, (u8, u64, u64)>,
    /// `VICTORY_LAND_LAZY=2`: blocks whose pages were made `PAGE_NOACCESS`
    /// because a piece of a card copy still waits for a title access. They
    /// are not in `protected`: a fault on one fetches the piece instead of
    /// opening a block as written.
    lazy: Blocks,
    /// The protection each lazy block had, to put back after the fetch.
    lazy_old: BTreeMap<usize, u32>,
}

impl Guards {
    /// `block` is left open at frame `now` ([`guard_lazy_on`]).
    fn lazy(&self, block: usize, now: u64) -> bool {
        self.heat.get(&block).is_some_and(|&(_, _, until)| until > now)
    }

    /// The askings of `[first, last)` at frame `now` found `written` (sorted)
    /// written: the streaks of the blocks go on or end ([`guard_lazy_on`]).
    fn warm(&mut self, first: usize, last: usize, written: &[usize], now: u64) {
        let gone: Vec<usize> = self
            .heat
            .range(first..last)
            .filter(|&(block, &(_, at, until))| at < now && until <= now && written.binary_search(block).is_err())
            .map(|(&block, _)| block)
            .collect();
        for block in gone {
            self.heat.remove(&block);
        }
        for &block in written {
            let room = self.heat.len() < LAZY_MOST;
            match self.heat.get_mut(&block) {
                Some((streak, at, until)) => {
                    if *at == now {
                        continue;
                    }
                    if *until != 0 && *until <= now {
                        // Its time is up: guarded again, a streak anew.
                        *streak = 0;
                        *until = 0;
                    }
                    *streak = streak.saturating_add(1);
                    *at = now;
                    if *streak >= LAZY_AFTER && *until == 0 {
                        *until = now + LAZY_FRAMES;
                    }
                }
                None if room => {
                    self.heat.insert(block, (1, now, 0));
                }
                None => {}
            }
        }
    }

    fn left_alone(&self, block: usize) -> bool {
        self.kernel.iter().chain(&self.changing).any(|&(first, last)| (first..last).contains(&block))
    }

    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        self.opened.get(&block).is_some_and(|&(at, hot)| at.elapsed() < rest.max(hot))
    }

    /// A write fault opened `block`.
    fn opened(&mut self, block: usize) {
        self.opened_at(block, std::time::Instant::now(), hot());
    }

    /// A write fault opened `block` at `at`; `hot`, as the faulting thread
    /// found [`hot`].
    fn opened_at(&mut self, block: usize, at: std::time::Instant, hot: Option<std::time::Duration>) {
        const MANY: usize = 1 << 13;
        if self.opened.len() >= MANY {
            self.opened.retain(|_, (at, hot)| at.elapsed() < (*hot).max(std::time::Duration::from_millis(50)));
            if self.opened.len() >= MANY {
                self.opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        // Opened again within that time after its last rest: it rests that
        // long now.
        let hot = hot
            .filter(|&keep| {
                self.opened.get(&block).is_some_and(|&(before, rested)| at.saturating_duration_since(before) < rested.max(rest()) + keep)
            })
            .unwrap_or_default();
        self.opened.insert(block, (at, hot));
    }

    /// `block`'s page is guarded together with its other views ([`ALIASED`]
    /// first).
    fn alias(&mut self, block: usize) {
        ALIASED.set(block);
        self.aliased.insert(block);
    }

    fn unalias(&mut self, block: usize) {
        if self.aliased.remove(block) {
            ALIASED.clear(block);
        }
    }
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: Blocks::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    held: Blocks::new(),
    foreign: BTreeSet::new(),
    kernel: Vec::new(),
    changing: Vec::new(),
    aliased: Blocks::new(),
    opened: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    heat: BTreeMap::new(),
    lazy: Blocks::new(),
    lazy_old: BTreeMap::new(),
});

/// The guards' lock, with what faults opened without it settled first
/// ([`settle`]).
fn guards() -> std::sync::MutexGuard<'static, Guards> {
    let mut g = match GUARDS.try_lock() {
        Ok(g) => g,
        // (Held by this, whoever panicked with it: not to be asked for again.)
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let began = crate::adapt::clock();
            let g = waited(3, || GUARDS.lock().unwrap_or_else(|e| e.into_inner()));
            crate::adapt::waited(crate::adapt::Lock::Guards, began);
            g
        }
    };
    settle(&mut g);
    g
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
struct Landed([std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 19;

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// The stamp of `page`'s last note, 0 for never.
    fn get(&self, page: usize) -> u32 {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return 0;
        };
        // SAFETY: null, or a piece, which is never freed.
        unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }
            .map_or(0, |piece| piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// A page's number, spread.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    // (`VICTORY_RAM_LAZY`: the guarded put does not fault into the handler.)
    crate::ram::lazy::commit(at, len);
    crate::ram::lazy::check_committed("landing", at, len);
    // The card's results go there: not made read-only by `VICTORY_ADAPTIVE`.
    crate::adapt::release(at, len, crate::adapt::Who::Card);
    {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
            }
        }
    }
    writing(at, len);
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::inplace::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    let mut before = Vec::with_capacity(spans.len());
    let noted;
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either.
    let elsewhere: Vec<(usize, Vec<usize>)> = spans.iter().flat_map(|&(at, len)| elsewhere(at, len)).collect();
    {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    {
        let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
        for &page in pages {
            let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
            match blocks.last_mut() {
                Some((last, parts)) if *last == block => *parts |= part,
                _ => blocks.push((block, part)),
            }
        }
        let mut held = WriteSet::lock(
            mask_of(blocks.iter().map(|b| b.0).chain(elsewhere.iter().flat_map(|(_, others)| others.iter().map(|other| other / PAGE)))),
        );
        // The number is taken with the shards held (see `note_all`).
        let now = next_asking();
        noted = now;
        let mut entries = Vec::new();
        for (block, parts) in blocks {
            let (was, mask) = held.note(block, parts, now);
            before.push((block, was));
            entries.push((block, mask));
        }
        for (_, others) in &elsewhere {
            WHOLE_FROM[4].fetch_add(others.len() as u64, std::sync::atomic::Ordering::Relaxed);
            for other in others {
                let (_, mask) = held.note(other / PAGE, WHOLE, now);
                entries.push((other / PAGE, mask));
            }
        }
        drop(held);
        if dirty_index_on() {
            journal_mut().bucket(now, entries);
        }
    }
    for &(at, len) in spans {
        // A placed texture there changes with no descriptor written.
        crate::descriptor::host::remapped(at, len);
    }
    for other in elsewhere.into_iter().flat_map(|(_, others)| others) {
        crate::descriptor::host::remapped(other, BLOCK);
    }
    (noted, before)
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let g = guards();
    (at / BLOCK..=(at + len - 1) / BLOCK)
        .all(|b| !g.clean.contains(b) && !g.absent.contains(b) && !g.protected.contains(b))
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1) || {
            let g = guards_timed();
            g.protected.contains(first) || g.absent.contains(first)
        });
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with the lock not held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    let unsure: Vec<usize> = {
        let g = guards_timed();
        if clean_or_lazy(&g, first, last) && !BESIDE.any(first, last) && !unsettled(first, last) {
            // Nothing written, mapped or new since the range was last taken
            // (a lazily guarded block cannot be written: see `published`).
            #[cfg(feature = "diagnostics")]
            tally(3, 1);
            return Some(Vec::new());
        }
        g.absent.range(first..last).filter(|block| !g.held.contains(*block)).collect()
    };
    let came = recheck_absent(first, unsure);
    let rest = rest();
    let mut g = guards_timed();
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    let written = written_blocks(&mut g, &came, first, last);
    if guard_lazy_on() {
        g.warm(first, last, &written, crate::frame::current());
    }
    let g = protect_written(g, &written, rest, None);
    drop(g);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    Some(written)
}

/// What Windows says of the absent blocks `unsure` (of a range from `first`):
/// whether each is view memory still. No lock held.
fn recheck_absent(first: usize, unsure: Vec<usize>) -> Vec<(usize, bool)> {
    let mut came: Vec<(usize, bool)> = Vec::new();
    let mut uncommitted_until = first;
    for block in unsure {
        // One question for the blocks of a region.
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block >= uncommitted_until {
            // The hole may have been given up, and its address be the
            // title's heap's, or code's, now: not ours to guard.
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
        }
    }
    came
}

/// The blocks of `[first, last)` that are neither clean nor known to be
/// holes, in order, after the holes `came` are noted. A frame asks about
/// some 10 GB of view memory, 150,000 blocks, nearly all clean.
fn written_blocks(g: &mut Guards, came: &[(usize, bool)], first: usize, last: usize) -> Vec<usize> {
    for &(block, view) in came {
        if g.absent.remove(block) && !view {
            g.foreign.insert(block);
        }
    }
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known = (g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word)) & !OPENING.word(word) & !TOLD.word(word);
        // A lazy block waits for a title access, not for a refresh: asking
        // about it here would guard it read-only and take the fault away.
        let known = known | LAZY.word(word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    written
}

/// Makes the `written` blocks (sorted) read-only again where they can be, a
/// run of neighbours in one call. `chunk`: `None` gives the lock up between
/// runs that are not neighbours (the title's faults wait for it); `Some(n)`
/// keeps it for `n` runs at a time ([`guard_batch_on`]). Returns the lock.
fn protect_written<'a>(
    mut g: std::sync::MutexGuard<'a, Guards>,
    written: &[usize],
    rest: std::time::Duration,
    chunk: Option<usize>,
) -> std::sync::MutexGuard<'a, Guards> {
    let lazy = guard_lazy_on();
    let frame = crate::frame::current();
    let mut calls = 0;
    let mut run: Option<(usize, usize)> = None;
    for &block in written {
        if let Some((from, to)) = run
            && to != block
        {
            protect(&mut g, from, to);
            run = None;
            calls += 1;
            match chunk {
                // Faults of the title's wait for the lock: each block is
                // done on its own, and looked at anew below.
                None => {
                    drop(g);
                    g = guards_timed();
                }
                Some(n) if calls >= n => {
                    calls = 0;
                    drop(g);
                    g = guards_timed();
                }
                Some(_) => {}
            }
        }
        // Opened by a fault that took no lock, or another view of such a
        // block's page, and not settled yet: told as written, and left as it
        // is (`OPENING`).
        if unsettled(block, block + 1) {
            if let Some((from, to)) = run.take() {
                protect(&mut g, from, to);
            }
            continue;
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if g.protected.contains(block) {
            // Read-only by way of another view of its page, or not clean
            // because one could not be made so. (Or clean, and bytes were put
            // in beside the guard: it stays.)
            if let Some((from, to)) = run.take() {
                protect(&mut g, from, to);
            }
            if g.clean.contains(block) {
                continue;
            }
            if cover(&mut g, block, block + 1) {
                g.clean.insert(block);
            }
        } else if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) && !g.lazy.contains(block) && !(lazy && g.lazy(block, frame)) {
            if crate::adapt::on() && crate::adapt::view_hot(block) {
                // Written again and again within the frame: guarded once at
                // the end of the submission ([`rearm_deferred`]), told as
                // written by every asking until then.
                if let Some((from, to)) = run.take() {
                    protect(&mut g, from, to);
                }
                crate::adapt::defer(block);
            } else {
                run = Some((run.map_or(block, |r| r.0), block + 1));
            }
        } else if let Some((from, to)) = run.take() {
            protect(&mut g, from, to);
        }
    }
    if let Some((from, to)) = run {
        protect(&mut g, from, to);
    }
    g
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &mut Guards, from: usize, to: usize) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too. Where one
/// cannot be (the kernel writes through it now, or the runtime is changing
/// it), a write through it would not be seen: that block is not clean, and
/// told as written at every asking, until it can. Whether all are covered.
fn cover(g: &mut Guards, from: usize, to: usize) -> bool {
    let mut all = true;
    for (page, others) in elsewhere(from * BLOCK, (to - from) * BLOCK) {
        let block = page / BLOCK;
        if g.lazy.contains(block) {
            continue; // a lazy guard is not a clean, write-watched block
        }
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.alias(block);
        let mut covered = true;
        for other in others {
            covered &= protect_alias(g, other / BLOCK);
        }
        if !covered {
            all = false;
            g.clean.remove(block);
        }
    }
    all
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
fn protect_alias(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    // A lazy guard owns its protection: making it read-only here would take
    // away the fault that brings the piece down.
    if g.lazy.contains(block) {
        return false;
    }
    g.alias(block);
    // (After its `ALIASED` bit: a fault that did not see that one is seen
    // here.) Being opened: writable, whatever the notes say.
    if OPENING.any(block, block + 1) {
        return false;
    }
    if g.protected.contains(block) {
        return true;
    }
    if g.left_alone(block) {
        return false;
    }
    // A view in the runtime's books alone ([`use_soft_views`]): nothing
    // writes through it before a fault makes it a mapping of the host's,
    // which opens it and every other view of its page
    // ([`title_memory_made_real`]). Guarded in the books, with no call to
    // the host, which has a placeholder there and would refuse: then the
    // view guarded with it was never clean and copied again at every asking
    // (run xw-lazy, `VICTORY_LAZY_VIEWS=1`: 2.4 to 3.4 GB of copies a frame,
    // 2 fps).
    if soft_block(block) {
        PROTECTED.set(block);
        g.protected.insert(block);
        SOFT_GUARDS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    if g.rests(block, rest()) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { vprotect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old, Why::Alias) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        #[cfg(feature = "diagnostics")]
        crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { vprotect((block * BLOCK) as *const _, BLOCK, old, &mut old, Why::Undo) };
    }
    PROTECTED.clear(block);
    false
}

/// Since the last frame line: blocks guarded after a copy that had been
/// guarded already in the same frame, and in the frame before (opened in
/// between: a block that keeps being written, and guarded again).
pub(crate) static GUARDED_AGAIN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Notes blocks `[from, to)` guarded now, for [`GUARDED_AGAIN`].
fn note_guarded_again(from: usize, to: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);
    let frame = crate::frame::current();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let last = last.get_or_insert_with(Default::default);
    if last.len() > 1 << 20 {
        last.clear();
    }
    for block in from..to {
        match last.insert(block, frame) {
            Some(f) if f == frame => GUARDED_AGAIN[0].fetch_add(1, Relaxed),
            Some(f) if f + 1 == frame => GUARDED_AGAIN[1].fetch_add(1, Relaxed),
            _ => 0,
        };
    }
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            vprotect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
                Why::Guard,
            ) != 0
        };
        if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { vprotect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old, Why::Undo) };
            done = false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (to - from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        done
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
        note_guarded_again(from, to);
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    // Views in the runtime's books alone ([`use_soft_views`]) are guarded
    // there: the host has a placeholder at their addresses, would refuse,
    // and the block would count as not there. Nothing writes through one
    // before a fault makes it real, which opens it
    // ([`title_memory_made_real`]).
    let soft = soft_runs(from * BLOCK, (to - from) * BLOCK);
    let in_books = |block: usize| soft.iter().any(|&(at, n)| at <= block * BLOCK && (block + 1) * BLOCK <= at + n);
    let has_lazy = g.lazy.range(from..to).next().is_some();
    if soft.is_empty() && !has_lazy && set(from, to) {
        note(g, from, to);
        return;
    }
    let mut uncommitted_until = from;
    for block in from..to {
        if g.lazy.contains(block) {
            // Left to the fault that fetches its piece.
            continue;
        }
        if in_books(block) {
            note(g, block, block + 1);
            SOFT_GUARDS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        // (Not one question a block of a region that is not there.)
        if block >= uncommitted_until && set(block, block + 1) {
            note(g, block, block + 1);
            continue;
        }
        PROTECTED.clear(block);
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block < uncommitted_until {
            g.absent.insert(block);
            if known_holes() && placeholder(block) {
                g.held.insert(block);
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, whether they are opened as well ([`open_one_view`]) or
/// not.
fn open(g: &mut Guards, start: usize, end: usize) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    let mut blocks: Vec<usize> = g.protected.range(first..last).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = g.aliased.range(first..last).collect();
    if !aliased.is_empty() {
        let one = open_one_view();
        for block in aliased {
            g.unalias(block);
            for other in crate::inplace::pages_of(block * BLOCK) {
                let other = other / BLOCK;
                if one {
                    // Before the first can be written.
                    g.clean.remove(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                g.unalias(other);
                if !(first..last).contains(&other) && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// Gives write access back to `blocks`, guarded ones.
fn unguard(g: &mut Guards, blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
    }
    let mut open: Vec<usize> = Vec::with_capacity(blocks.len());
    for &block in blocks {
        if g.lazy.contains(block) {
            // A held piece's no-access stays (the fault that fetches it);
            // its release gives the opened block read-write.
            g.lazy_old.insert(block, PAGE_READWRITE);
            PROTECTED.clear(block);
            continue;
        }
        open.push(block);
    }
    open.sort_unstable();
    open.dedup();
    open_runs(&open, |block| PROTECTED.clear(block));
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

/// Gives write access back to `blocks` (sorted, ours, made read-only by us),
/// then calls `done` for each. Blocks that follow one another go back in one
/// call where Windows says (`VirtualQuery`) that the run lies in one region
/// of one allocation, read-only or read-write throughout: that call does
/// what one call a block did, the old protection of every block being one
/// that is ours. Anything else, block by block as before: a block whose old
/// protection was not ours (other memory's, code's say) gets it back.
fn open_runs(blocks: &[usize], mut done: impl FnMut(usize)) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    let mut i = 0;
    while i < blocks.len() {
        let mut n = 1;
        while i + n < blocks.len() && blocks[i + n] == blocks[i] + n {
            n += 1;
        }
        // Of the run of neighbours, the part from its first block that one
        // region of ours holds.
        let first = blocks[i];
        let k = if n > 1 { ours_from(first * BLOCK, n * BLOCK) / BLOCK } else { 0 };
        if k > 1 {
            let mut old = 0;
            // SAFETY: blocks we made read-only, one region (just asked).
            let ok = unsafe { vprotect((first * BLOCK) as *const _, k * BLOCK, PAGE_READWRITE, &mut old, Why::OursOpen) } != 0;
            if ok && matches!(old, PAGE_READONLY | PAGE_READWRITE) {
                JOINED_OPENS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                JOINED_OPENS[1].fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
                (first..first + k).for_each(&mut done);
                i += k;
                continue;
            }
            if ok {
                // Changed under us after the question: as it was, then one
                // at a time below.
                let mut unused = 0;
                // SAFETY: as above.
                unsafe { vprotect((first * BLOCK) as *const _, k * BLOCK, old, &mut unused, Why::Undo) };
            }
        }
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe {
            if vprotect((first * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old, Why::OursOpen) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                // Not what we left there: the address is other memory's
                // (code's, say), which keeps its protection.
                vprotect((first * BLOCK) as *const _, BLOCK, old, &mut old, Why::Undo);
            }
        }
        done(first);
        i += 1;
    }
}

/// Since the last frame line: opens of several blocks in one call
/// ([`open_runs`]), and their blocks.
pub(crate) static JOINED_OPENS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// How many bytes of `[at, at + len)` from `at` on are committed memory of
/// one allocation, read-only or read-write throughout (one region of the
/// kernel's, as `VirtualQuery` gives them); 0 if `at` is not.
fn ours_from(at: usize, len: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && info.State == MEM_COMMIT && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE) && info.BaseAddress as usize == at {
        info.RegionSize.min(len)
    } else {
        0
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // (`VICTORY_RAM_LAZY`: the kernel's write would fail on a page the title
    // has not touched yet, and its copy's bytes were lost: run 729.)
    crate::ram::lazy::commit(at, len);
    crate::ram::lazy::check_committed("writing", at, len);
    // Blocks read-only by `VICTORY_ADAPTIVE`: the kernel's write would fail.
    crate::adapt::release(at, len, crate::adapt::Who::Kernel);
    // A GPU-resident piece there comes down first: the kernel's write does
    // not fault, and would meet the no-access guard.
    if crate::host::gpu_owned::any() {
        crate::host::lazy_land::ensure(at, len);
    }
    crate::zerocopy::title_writes(at, len);
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        let mut g = guards_timed();
        let opened = open(&mut g, at, at.saturating_add(len));
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
            crate::faultbook::note(crate::faultbook::What::Ours, at / BLOCK, last, opened as u64);
        }
        let _ = opened;
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    // (`VICTORY_RAM_LAZY`: the kernel's write would fail on a page not
    // committed yet.)
    crate::ram::lazy::commit(at, len);
    crate::ram::lazy::check_committed("kernel_writing", at, len);
    crate::adapt::release(at, len, crate::adapt::Who::Kernel);
    // As in [`writing`].
    if crate::host::gpu_owned::any() {
        crate::host::lazy_land::ensure(at, len);
    }
    crate::zerocopy::title_writes(at, len);
    // The kernel's write does not fault into the handler.
    materialize(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    {
        let mut g = guards_timed();
        open(&mut g, at, at.saturating_add(len));
        if len != 0 {
            // Nothing known of them stands while they are left alone.
            let absent: Vec<usize> = g.absent.range(first..last).collect();
            for block in absent {
                g.absent.remove(block);
                if g.held.remove(block) {
                    PUBLISHED.clear(block);
                }
            }
            g.kernel.push((first, last));
        }
    }
    crate::descriptor::host::remapped(at, len);
    KernelWrite(first, if len == 0 { first } else { last })
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        let mut g = guards();
        if let Some(i) = g.kernel.iter().position(|&r| r == (self.0, self.1)) {
            g.kernel.swap_remove(i);
        }
    }
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    crate::zerocopy::title_writes(at, len);
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !ranges.iter().any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK))) {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let mut g = guards();
    let blocks: Vec<usize> =
        ranges.iter().flat_map(|&(at, n)| g.protected.range(at / BLOCK..(at + n).div_ceil(BLOCK)).collect::<Vec<_>>()).collect();
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    unguard(&mut g, &blocks);
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &other in &others {
        g.clean.remove(other / BLOCK);
        PUBLISHED.clear(other / BLOCK);
    }
    open(&mut g, at, at.saturating_add(len));
    for other in others {
        open(&mut g, other, other + BLOCK);
        if CHANGING.get().0 {
            CHANGING.set((true, true));
            g.changing.push((other / BLOCK, other / BLOCK + 1));
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

impl Drop for Remapping {
    fn drop(&mut self) {
        // The change is done: what is there now may be guarded.
        if CHANGING.replace((false, false)).1 {
            guards().changing.clear();
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    while changes() == now && started.elapsed().as_millis() < 2 {
        for _ in 0..50 {
            std::hint::spin_loop();
        }
    }
}

/// [`changes`], when no change is under way (or one has been for a second).
fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open(&mut guards(), at, at + 1) != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    Remapping(changing)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds [`GUARDS`], which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::adapt::forget(at, len);
    crate::host::lazy_land::remapped(at, len);
    crate::texback::remapped(at, len);
    open(&mut title_memory_changed(at, len), at, at.saturating_add(len));
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    crate::adapt::forget(at, len);
    crate::host::lazy_land::remapped(at, len);
    crate::texback::remapped(at, len);
    let mut g = title_memory_changed(at, len);
    if CHANGING.get().0 && len != 0 {
        CHANGING.set((true, true));
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        match g.changing.last_mut() {
            Some(before) if before.1 == first => before.1 = last,
            _ => g.changing.push((first, last)),
        }
    }
    let blocks: Vec<usize> = g.protected.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).collect();
    for block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
        PROTECTED.clear(block);
    }
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    crate::adapt::forget(at, len);
    crate::host::lazy_land::remapped(at, len);
    crate::shadow::write_combined_freed(at, len);
    if len != 0 {
        crate::gpu_ro::set_range(at, len, false);
    } else {
        let end = allocation_end(at, at);
        if end > at {
            crate::gpu_ro::set_range(at, end - at, false);
        }
    }
    let mut g = guards();
    let first = at / BLOCK;
    let noted = [g.protected.range(first..).next(), g.absent.range(first..).next(), g.foreign.range(first..).next().copied()];
    let Some(noted) = noted.into_iter().flatten().min() else {
        return;
    };
    let end = if len != 0 {
        at.saturating_add(len).div_ceil(BLOCK)
    } else {
        allocation_end(at, noted * BLOCK).div_ceil(BLOCK)
    };
    if noted >= end {
        return;
    }
    let absent: Vec<usize> = g.absent.range(first..end).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(first..end).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only.)
    open(&mut g, at, end * BLOCK);
}

/// The title is about to change the protection of `[at, at + len)` itself
/// (its `VirtualProtect`): blocks made read-only by `VICTORY_ADAPTIVE` there
/// are given their write access back first, so that what it is told was
/// there, and what it sets, are its own.
pub fn title_memory_protecting(at: usize, len: usize) {
    crate::adapt::release(at, len, crate::adapt::Who::Title);
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// Tells what keeps track of what title memory shows; the guards, with no
/// block of the range known unmapped.
fn title_memory_changed(at: usize, len: usize) -> std::sync::MutexGuard<'static, Guards> {
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    let mut g = guards();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    // Nothing of the range is known any more: told as written at the next
    // asking anyway. (A bit left would keep a hole mapped there from being
    // known by its bits.)
    BESIDE.clear_all(range.start, range.end);
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(range.clone()).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    let aliased: Vec<usize> = g.aliased.range(range.clone()).collect();
    for block in aliased {
        g.unalias(block);
    }
    // What the title wrote again and again there was another page ([`hot`]).
    if hot().is_some() || cfg!(test) {
        g.opened.retain(|block, (_, hot)| hot.is_zero() || !range.contains(block));
    }
    g
}

/// The runtime's way to make title memory it mapped only in its books
/// real (`xmem`, `VICTORY_LAZY_VIEWS=1`): `(address, bytes)` makes every
/// such view that overlaps the range a mapping of the host's, and says
/// whether there was one (and all of them could be made).
static LAZY_VIEWS: std::sync::OnceLock<fn(usize, usize) -> bool> = std::sync::OnceLock::new();

/// The runtime maps title memory lazily: views it tells of (as mapped, by
/// [`title_memory_remapped`] and `title_memory_view`) may be no mapping of
/// the host's until something touches them. `materialize` makes them one.
pub fn use_lazy_views(materialize: fn(usize, usize) -> bool) {
    let _ = LAZY_VIEWS.set(materialize);
}

/// Makes title memory `[at, at + len)` that the runtime mapped lazily a
/// mapping of the host's ([`use_lazy_views`]); whether any of it was lazy.
/// Called before every touch of title memory the fault handler below does
/// not see: reads and writes through the kernel, protection changes, and
/// questions to Windows about the pages. (A fault in title memory, the
/// title's or ours, comes to [`install`]'s handler, which asks first.)
pub(crate) fn materialize(at: usize, len: usize) -> bool {
    match soft() {
        Some(soft) => (soft.materialize)(at, len.max(1)),
        None => LAZY_VIEWS.get().is_some_and(|f| f(at, len.max(1))),
    }
}

/// What the runtime gives for the views it keeps in its books alone
/// (`xmem`, `VICTORY_SOFT_VIEWS`): title memory it tells of as mapped
/// ([`title_memory_remapped`], `title_memory_view`) where the host has a
/// placeholder and no view, until the title's CPU touches it.
///
/// With these the GPU side leaves such a view as it is where it can: it
/// reads its bytes from the pages ([`SoftViews::read`], `crate::host`'s
/// reads; a texture all or partly in such views is read through a copy),
/// takes it for committed (`crate::texture::committed`) and guards it in
/// the books ([`protect_here`], [`protect_alias`]: no protection change, no
/// question to the host). Whatever else touches one makes it a mapping of
/// the host's first: a fault, the title's or ours (the handler below), and
/// what that handler does not see ([`materialize`]: our writes through the
/// kernel, the kernel's writes the runtime announces).
pub struct SoftViews {
    /// `(address, bytes)`: makes every such view that overlaps the range a
    /// mapping of the host's; whether there was one and all could be made.
    pub materialize: fn(usize, usize) -> bool,
    /// The same for an access that faulted: `(address, the code's address)`.
    pub fault: fn(usize, usize) -> bool,
    /// `(address, to, bytes)`: if such a view holds `address`, copies its
    /// bytes from there on to `to`, to the view's end at most, and says
    /// `(true, bytes copied)`; else `(false, n)`: the next `n` bytes (up to
    /// `bytes`) are in no such view, and are read as other memory is.
    pub read: fn(usize, *mut u8, usize) -> (bool, usize),
    /// `(address, bytes)`: the parts of the range such views show, in
    /// order, those that touch as one: `(address, bytes)`.
    pub runs: fn(usize, usize) -> Vec<(usize, usize)>,
}

static SOFT_VIEWS: std::sync::OnceLock<SoftViews> = std::sync::OnceLock::new();

/// The runtime keeps views in its books alone ([`SoftViews`]).
pub fn use_soft_views(hooks: SoftViews) {
    let _ = SOFT_VIEWS.set(hooks);
}

pub(crate) fn soft() -> Option<&'static SoftViews> {
    SOFT_VIEWS.get()
}

/// The parts of `[at, at + len)` that views in the runtime's books alone
/// show ([`SoftViews::runs`]); none without such views.
pub(crate) fn soft_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    match soft() {
        Some(soft) if len != 0 => (soft.runs)(at, len),
        _ => Vec::new(),
    }
}

/// Whether a view in the runtime's books alone shows all of `block`.
fn soft_block(block: usize) -> bool {
    soft_runs(block * BLOCK, BLOCK) == [(block * BLOCK, BLOCK)]
}

/// Since the start: blocks of views in the runtime's books alone guarded
/// there ([`protect_here`]), and such blocks guarded there as another view
/// of a page that is guarded ([`protect_alias`]).
static SOFT_GUARDS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`SOFT_GUARDS`], for the runtime's line about its views.
pub fn soft_view_guards() -> [u64; 2] {
    [0, 1].map(|i| SOFT_GUARDS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The runtime made a view it had in its books alone a mapping of the
/// host's, read-write, at `[at, at + len)` ([`SoftViews`]): from now on the
/// title writes through it without a fault. What was guarded of it in the
/// books is opened, and with it every other view of its pages
/// ([`open`]): all of them count as written at the next asking. Called when
/// the view is there (as [`title_memory_remapped`] is), with the runtime's
/// lock on its views held.
pub fn title_memory_made_real(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut g = guards();
    open(&mut g, at, at.saturating_add(len));
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        let started = std::time::Instant::now();
        // What the handler opens is counted as opened for a fault.
        let was = IN_FAULT.with(|f| f.replace(true));
        // SAFETY: the same exception record, passed on.
        let done = unsafe { on_write_inner(info) };
        IN_FAULT.with(|f| f.set(was));
        // SAFETY: as above.
        let r = unsafe { &*(*info).ExceptionRecord };
        if done == EXCEPTION_CONTINUE_EXECUTION
            && r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && r.ExceptionInformation[0] == 1
        {
            PROTECTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            PROTECTS[3].fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        done
    }
    unsafe extern "system" fn on_write_inner(info: *mut EXCEPTION_POINTERS) -> i32 {
        let _fault = crate::timeline::span("a fault looked at");
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        // A fault of our own copies (`crate::safecopy`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        // `VICTORY_LAND_LAZY=2`: the first access to a guarded page brings its
        // piece down. This comes before the soft-view and write-watch paths:
        // the page is no-access, not read-only, and a write is not a dirty bit
        // to open. A fault of our own safe copies still fails that copy first.
        let access = r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS && r.NumberParameters >= 2;
        if ours.is_none()
            && access
            && LAZY.any(r.ExceptionInformation[1] / BLOCK, r.ExceptionInformation[1] / BLOCK + 1)
        {
            let began = std::time::Instant::now();
            let at_fault = r.ExceptionInformation[1];
            let write = r.ExceptionInformation[0] == WRITE;
            let rip = r.ExceptionAddress as usize;
            if crate::host::lazy_land::fault(at_fault, write, began.elapsed().as_micros() as u64, rip) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // A guard left with no piece behind it must not fault forever.
            lazy_release(at_fault, BLOCK);
            if writable(at_fault) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        } else if ours.is_none() && access && crate::host::lazy_land::guards_on() && writable(r.ExceptionInformation[1]) {
            // The guard went between the fault and this look (another
            // thread's fetch of the piece released it: run 478 ended on a
            // read of a page that was read-write by then). The access can
            // be made now; run it again.
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Memory the runtime mapped lazily: mapped now, and the access is
        // made again (any access, the title's or ours).
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && match soft() {
                // (Counted by whose code it was: the title's own touch of a
                // view is what the books cannot spare it.)
                Some(soft) => (soft.fault)(r.ExceptionInformation[1], r.ExceptionAddress as usize),
                None => materialize(r.ExceptionInformation[1], 1),
            }
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return match ours {
                Some(exit) => fail(exit),
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => EXCEPTION_CONTINUE_SEARCH,
            };
        }
        let at = r.ExceptionInformation[1];
        let block = at / BLOCK;
        // A block made read-only by `VICTORY_ADAPTIVE`: its write access back,
        // the write made again (the kernel's write watch names its pages).
        if crate::adapt::fault(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // A write where a submission in the air reads in place
        // (`VICTORY_ZERO_COPY`): that memory is a copy from now on.
        crate::zerocopy::title_writes(at, 1);
        if ours.is_none()
            && PROTECTED.any(block, block + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *context }, at)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if unlocked() && PROTECTED.any(block, block + 1) {
            if open_unlocked(block) {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // Another thread is opening it so: writable in a few
            // microseconds, with no lock waited for.
            let began = std::time::Instant::now();
            // The protection is asked about at a few moments only
            // (`VICTORY_FAULT_WAIT_SPACED`, on unless `0`): asked between
            // every 64 spins, the title's threads faulting on one block
            // made 9 ms a frame of `VirtualQuery` calls (run 807), each a
            // turn of the address space's lock the opening thread's
            // `VirtualProtect` waits behind.
            let spaced = fault_wait_spaced();
            let mut next_us = if spaced { 2 } else { 0 };
            while OPENING.any(block, block + 1) && began.elapsed().as_micros() < 100 {
                let now_us = began.elapsed().as_micros();
                if now_us >= next_us {
                    if writable(at) {
                        #[cfg(feature = "diagnostics")]
                        crate::faultbook::note(crate::faultbook::What::Open, block, began.elapsed().as_nanos() as usize, 0);
                        return EXCEPTION_CONTINUE_EXECUTION;
                    }
                    if spaced {
                        next_us = (now_us * 2).max(now_us + 4);
                    }
                }
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
            }
            if spaced && writable(at) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            #[cfg(feature = "diagnostics")]
            FAULTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason).
        let fault_began = crate::adapt::clock();
        for _ in 0..3 {
            if !PROTECTED.any(block, block + 1) && writable(at) {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Open, block, 0, 0);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            #[cfg(feature = "diagnostics")]
            let began = std::time::Instant::now();
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            let mut g = guards();
            #[cfg(feature = "diagnostics")]
            let waited = began.elapsed();
            let opened = open(&mut g, at, at + 1);
            if opened != 0 {
                // Renderer port #2's fallback says who wrote a block of the heap.
                crate::port_descriptors::faulted(at, r.ExceptionAddress as usize);
                g.opened(block);
                drop(g);
                crate::adapt::view_faulted(block, fault_began);
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
                    let held = (began.elapsed() - waited).as_nanos() as u64;
                    FAULTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    FAULTS[1].fetch_add(ns as u64, std::sync::atomic::Ordering::Relaxed);
                    FAULTS[2].fetch_add(held, std::sync::atomic::Ordering::Relaxed);
                    crate::faultbook::note(crate::faultbook::What::Fault, block, opened << 32 | ns, held);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => fail(exit),
            None if came_back(at, true) => EXCEPTION_CONTINUE_EXECUTION,
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// A runtime that keeps views in its books alone, for tests
/// ([`use_soft_views`]; one set of hooks for the whole test process).
#[cfg(test)]
pub(crate) mod test_books {
    /// What that runtime keeps in its books alone: address, bytes, and
    /// where their pages are (0: nowhere, never read); apart from each other.
    pub(crate) static IN_BOOKS: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());

    /// Its hooks: the views are [`IN_BOOKS`], read from their pages; it
    /// makes none real itself.
    pub(crate) fn books() {
        super::use_soft_views(super::SoftViews {
            materialize: |_, _| false,
            fault: |_, _| false,
            read: |at, to, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let readable = |view: &&(usize, usize, usize)| view.2 != 0 && (view.0..view.0 + view.1).contains(&at);
                if let Some(&(base, bytes, pages)) = views.iter().find(readable) {
                    let n = (base + bytes - at).min(len);
                    // SAFETY: the test's pages hold the view's bytes, and
                    // its `to` as many as it asked for.
                    unsafe { std::ptr::copy_nonoverlapping((pages + (at - base)) as *const u8, to, n) };
                    return (true, n);
                }
                let next = views.iter().filter(|view| view.2 != 0).map(|view| view.0).filter(|&base| base > at).min();
                (false, next.map_or(len, |next| (next - at).min(len)))
            },
            runs: |at, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let mut runs: Vec<(usize, usize)> = views
                    .iter()
                    .map(|&(base, bytes, _)| (base.max(at), (base + bytes).min(at + len)))
                    .filter(|&(from, to)| from < to)
                    .map(|(from, to)| (from, to - from))
                    .collect();
                runs.sort_unstable();
                runs
            },
        });
    }
}

#[cfg(test)]
mod parts_tests {
    use super::*;

    /// A block written at four frames in a row is left open for a while,
    /// one found clean ends its streak.
    #[test]
    fn a_block_written_every_frame_goes_lazy_and_back() {
        let mut g = Guards {
            protected: Blocks::new(),
            clean: Blocks::new(),
            absent: Blocks::new(),
            held: Blocks::new(),
            foreign: BTreeSet::new(),
            kernel: Vec::new(),
            changing: Vec::new(),
            aliased: Blocks::new(),
            opened: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            heat: BTreeMap::new(),
            lazy: Blocks::new(),
            lazy_old: BTreeMap::new(),
        };
        for frame in 10..13 {
            g.warm(5, 9, &[7], frame);
            assert!(!g.lazy(7, frame));
        }
        g.warm(5, 9, &[7], 13);
        assert!(g.lazy(7, 14) && g.lazy(7, 13 + LAZY_FRAMES - 1) && !g.lazy(7, 13 + LAZY_FRAMES));
        // Time is up, written again: a streak anew.
        g.warm(5, 9, &[7], 13 + LAZY_FRAMES);
        assert!(!g.lazy(7, 14 + LAZY_FRAMES));
        // Clean at a later frame: forgotten.
        g.warm(5, 9, &[], 14 + LAZY_FRAMES);
        assert!(g.heat.is_empty());
    }

    /// The table answers the same as a walk of the ranges, including
    /// ranges that reach further than a later one's start.
    #[test]
    fn an_ahead_lookup_table_covers_asked_ranges() {
        let mut cover = AheadCover::of(&[(20, 40), (10, 30), (80, 90)]);
        assert!(cover.covers(10, 30));
        assert!(cover.covers(20, 40));
        assert!(cover.covers(80, 90));
        assert!(!cover.covers(41, 42));
        assert!(!cover.covers(0, 10));
        cover.add(50, 60);
        assert!(cover.covers(50, 60));
        assert!(!cover.covers(49, 60));
        cover.add(45, 85);
        assert!(cover.covers(70, 85));
        assert!(cover.covers(80, 90));
        assert!(!cover.covers(70, 91));
    }

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let _watch = crate::test_serial::watch();
        let mut j = Pages::new();
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3).0, 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4).0, 3);
        assert_eq!(j.note(7, 0b10_0000, 6).0, 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8).0, 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9).0, 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }

    #[test]
    fn whole_page_stamps_keep_later_single_parts_apart() {
        let mut stamps = [2u64; PARTS];
        stamp_parts(&mut stamps, WHOLE, 5);
        assert!(stamps.iter().all(|&at| at == 5));
        stamp_parts(&mut stamps, 0b1001, 9);
        let since: u16 = (0..PARTS).filter(|&k| stamps[k] > 5).map(|k| 1 << k).fold(0, |a, b| a | b);
        assert_eq!(since, 0b1001);
        // A take at the whole-page asking sees nothing due afterwards.
        assert!((0..PARTS).all(|k| stamps[k] <= 5 || k == 0 || k == 3));
    }
}

#[cfg(test)]
mod epoch_tests {
    use super::*;

    /// A note of one page only ends the stamps that hold that page.
    #[test]
    fn a_page_epoch_only_changes_its_own_ranges() {
        let _watch = crate::test_serial::watch();
        let epochs = Epochs::new();
        epochs.bump(5);
        assert_eq!(epochs.sum(0, 4), 0);
        assert_eq!(epochs.sum(4, 5), 0);
        assert_eq!(epochs.sum(5, 6), 1);
        assert_eq!(epochs.sum(4, 7), 1);
        epochs.bump(6);
        assert_eq!(epochs.sum(5, 6), 1);
        assert_eq!(epochs.sum(5, 7), 2);
        assert_eq!(epochs.sum(0, 7), 2);
    }

    /// The counters cross a 4 GiB piece without losing a bump.
    #[test]
    fn page_epochs_join_at_the_piece_boundary() {
        let _watch = crate::test_serial::watch();
        let epochs = Epochs::new();
        let last = Epochs::PAGES - 1;
        epochs.bump(last);
        epochs.bump(Epochs::PAGES);
        assert_eq!(epochs.sum(0, Epochs::PAGES), 1);
        assert_eq!(epochs.sum(Epochs::PAGES, Epochs::PAGES + 1), 1);
        assert_eq!(epochs.sum(last, Epochs::PAGES + 1), 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn runs_of_blocks_open_in_one_call_and_others_as_before() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, VirtualProtect, VirtualQuery};
        let protection = |at: usize| {
            // SAFETY: plain data.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer.
            assert_ne!(unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) }, 0);
            info.Protect
        };
        // Six blocks of one allocation; 64 KiB aligned, as allocations are.
        // SAFETY: an allocation of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 6 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(at != 0 && at % BLOCK == 0);
        let first = at / BLOCK;
        let mut old = 0;
        // SAFETY: as above. Blocks 0-2 and 4 read-only (ours), 3 no-access
        // (not ours), 5 read-write.
        unsafe {
            VirtualProtect(at as *const _, 3 * BLOCK, PAGE_READONLY, &mut old);
            VirtualProtect((at + 3 * BLOCK) as *const _, BLOCK, PAGE_NOACCESS, &mut old);
            VirtualProtect((at + 4 * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old);
        }
        let joined = JOINED_OPENS[0].load(Relaxed);
        let mut done = Vec::new();
        open_runs(&(first..first + 6).collect::<Vec<_>>(), |b| done.push(b - first));
        assert_eq!(done, [0, 1, 2, 3, 4, 5]);
        for k in [0, 1, 2, 4, 5] {
            assert_eq!(protection(at + k * BLOCK), PAGE_READWRITE, "block {k}");
        }
        assert_eq!(protection(at + 3 * BLOCK), PAGE_NOACCESS, "not ours: as it was");
        // 0-2 in one call (0-5 is not one region).
        assert!(JOINED_OPENS[0].load(Relaxed) > joined);
        assert_eq!(ours_from(at, 6 * BLOCK), 3 * BLOCK, "up to the no-access block");
        // SAFETY: as above.
        unsafe { VirtualProtect(at as *const _, 2 * BLOCK, PAGE_READONLY, &mut old) };
        assert_eq!(ours_from(at, 6 * BLOCK), 2 * BLOCK);
        assert_eq!(ours_from(at + 3 * BLOCK, 3 * BLOCK), 0, "no access: not ours");
        // SAFETY: as above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn protection_changes_are_counted_by_why_and_size() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        assert_eq!([1, 2, 3, 4, 15, 16, 100].map(size_class), [0, 1, 1, 2, 2, 3, 3]);
        // SAFETY: an allocation of our own, whole blocks.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        let before = [Why::Alias, Why::LazyRelease].map(|w| std::array::from_fn::<u64, 4, _>(|i| PROTECT_WHY[w as usize][i].load(Relaxed)));
        let mut old = 0;
        // SAFETY: as above.
        unsafe {
            assert_ne!(vprotect(at, 3 * BLOCK, PAGE_READONLY, &mut old, Why::Alias), 0);
            assert_ne!(vprotect(at, BLOCK, PAGE_READONLY, &mut old, Why::LazyRelease), 0);
        }
        let after = [Why::Alias, Why::LazyRelease].map(|w| std::array::from_fn::<u64, 4, _>(|i| PROTECT_WHY[w as usize][i].load(Relaxed)));
        assert!(after[0][0] > before[0][0] && after[0][2] >= before[0][2] + 3);
        // The second found the block read-only already.
        assert!(after[1][0] > before[1][0] && after[1][3] > before[1][3]);
        // SAFETY: as above.
        unsafe { VirtualFree(at, 0, MEM_RELEASE) };
    }

    #[test]
    fn epoch_sums_by_groups_are_the_page_sums() {
        let _watch = crate::test_serial::watch();
        let epochs = Box::new(Epochs::new());
        let naive = |e: &Epochs, first: usize, last: usize| -> u64 {
            (first..last)
                .map(|p| {
                    // SAFETY: as in `sum`.
                    let piece = e.0[p / Epochs::PAGES].load(std::sync::atomic::Ordering::Acquire);
                    unsafe { piece.as_ref() }.map_or(0, |piece| piece.pages[p % Epochs::PAGES].load(std::sync::atomic::Ordering::SeqCst))
                })
                .fold(0u64, u64::wrapping_add)
        };
        let base = 3 * Epochs::PAGES - 500;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        for _ in 0..3000 {
            epochs.bump(base + next() % 1200);
        }
        for _ in 0..400 {
            let a = base - 100 + next() % 1400;
            let b = a + next() % 700;
            let before = epochs.sum(a, b);
            assert_eq!(before, naive(&epochs, a, b), "{a}..{b}");
            // A bump inside changes the sum, one outside does not.
            if b > a {
                epochs.bump(a + next() % (b - a));
                assert_ne!(epochs.sum(a, b), before);
            }
            epochs.bump(b + 1);
            assert_eq!(epochs.sum(a, b), naive(&epochs, a, b));
        }
        // Whole groups, an empty range, a piece never made.
        assert_eq!(epochs.sum(base, base), 0);
        assert_eq!(epochs.sum(0, 4 * Epochs::GROUP), 0);
        let g = 2 * Epochs::PAGES;
        assert_eq!(epochs.sum(g, g + 8 * Epochs::GROUP), naive(&epochs, g, g + 8 * Epochs::GROUP));
    }

    #[test]
    fn a_range_is_known_when_each_block_is_published_or_lazy() {
        let _watch = crate::test_serial::watch();
        let (published, lazy) = (Box::new(super::Bits::new()), Box::new(super::Bits::new()));
        // Blocks 60..70 cross a word.
        for b in 60..64 {
            published.set(b);
        }
        for b in 64..70 {
            lazy.set(b);
        }
        assert!(super::all_either(&published, &lazy, 60, 70));
        assert!(super::all_either(&published, &lazy, 63, 65));
        assert!(!super::all_either(&published, &lazy, 59, 70));
        assert!(!super::all_either(&published, &lazy, 60, 71));
        assert!(!super::all_either(&published, &lazy, 60, 60));
        assert!(super::all_either(&lazy, &published, 64, 66));
    }

    /// The guard a GPU-resident (or lazily held) piece puts on its block:
    /// no access while it is on, the bit says so, and the release gives the
    /// old protection and clears the bit, block by block. Clearing a bit
    /// moves the process-wide epoch of the write watch, which other tests'
    /// refresh stamps lean on: it runs alone
    /// (`cargo test -p victory-gpu --lib -- --ignored a_held_block`).
    #[test]
    #[ignore = "moves the write watch's process-wide epoch; a process of its own"]
    fn a_held_block_is_no_access_until_released() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery};
        let protect = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: an address and an out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        // SAFETY: a fresh allocation of our own, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        assert_eq!(p % BLOCK, 0);
        assert_eq!(super::lazy_guard_why(p + BLOCK, 2 * BLOCK, false, false), Ok(()));
        assert_eq!(protect(p), PAGE_READWRITE);
        assert_eq!(protect(p + BLOCK), PAGE_NOACCESS);
        assert_eq!(protect(p + 2 * BLOCK), PAGE_NOACCESS);
        assert_eq!(protect(p + 3 * BLOCK), PAGE_READWRITE);
        assert!(super::lazy_any(p + BLOCK + 8, 8));
        assert!(!super::lazy_any(p, BLOCK));
        // A block guarded already is not guarded twice.
        assert_eq!(super::lazy_guard_why(p + 2 * BLOCK, BLOCK, false, false), Err(super::GuardRefused::Held));
        assert_eq!(protect(p + 2 * BLOCK), PAGE_NOACCESS);
        // Released one block at a time: the other stays.
        super::lazy_release(p + BLOCK, BLOCK);
        assert_eq!(protect(p + BLOCK), PAGE_READWRITE);
        assert!(!super::lazy_any(p + BLOCK, BLOCK));
        assert_eq!(protect(p + 2 * BLOCK), PAGE_NOACCESS);
        assert!(super::lazy_any(p + 2 * BLOCK, BLOCK));
        super::lazy_release(p, 4 * BLOCK);
        assert_eq!(protect(p + 2 * BLOCK), PAGE_READWRITE);
        assert!(!super::lazy_any(p, 4 * BLOCK));
        // SAFETY: readable again.
        assert_eq!(unsafe { ((p + 2 * BLOCK) as *const u8).read_volatile() }, 0);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// `VICTORY_GPU_RESIDENT=2`: a guarded clean view block is taken only
    /// when asked, goes back read-only and clean, and one opened meanwhile
    /// keeps its no-access and goes back read-write. Runs alone (as above).
    #[test]
    #[ignore = "moves the write watch's process-wide epoch; a process of its own"]
    fn a_guarded_block_is_taken_and_given_back_to_its_guard() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_BASIC_INFORMATION, MapViewOfFile, PAGE_NOACCESS, PAGE_READONLY,
            UnmapViewOfFile, VirtualQuery,
        };
        let protect = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: an address and an out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * BLOCK) as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some());
        assert_eq!(guard(view, view + 2 * BLOCK), Some(Vec::new()), "clean now");
        assert_eq!(protect(view), PAGE_READONLY);
        // Level 1 leaves it to the guards.
        assert_eq!(super::lazy_guard_why(view, BLOCK, false, false), Err(super::GuardRefused::Guarded));
        // Level 2 takes it, and gives it back read-only and clean.
        assert_eq!(super::lazy_guard_why(view, BLOCK, true, false), Ok(()));
        assert_eq!(protect(view), PAGE_NOACCESS);
        assert!(super::lazy_any(view, BLOCK));
        super::lazy_release(view, BLOCK);
        assert_eq!(protect(view), PAGE_READONLY);
        assert!(guards().clean.contains(view / BLOCK));
        // Opened (the kernel will write it) while taken: no-access stays,
        // and the release gives read-write.
        assert_eq!(super::lazy_guard_why(view + BLOCK, BLOCK, true, false), Ok(()));
        writing(view + BLOCK + 100, 13);
        assert_eq!(protect(view + BLOCK), PAGE_NOACCESS);
        assert!(!guards().protected.contains(view / BLOCK + 1));
        super::lazy_release(view + BLOCK, BLOCK);
        assert_eq!(protect(view + BLOCK), PAGE_READWRITE);
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    }

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        let _watch = crate::test_serial::watch();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        let _watch = crate::test_serial::watch();
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A flush's batched asking of the guards leaves a range whose first
    /// block the title has opened to the copy's update, unless
    /// `VICTORY_GUARD_BATCH_OPEN` takes it too; taken, the open block is told
    /// written and guarded again, as `guard` does it.
    #[test]
    fn the_guards_batch_takes_a_range_whose_first_block_is_open_when_asked_to() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of three blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (3 * BLOCK) as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 3 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        let first = view / BLOCK;
        let range = [(view, view + 3 * BLOCK)];
        for open_too in [false, true] {
            assert!(guard(view, view + 3 * BLOCK).is_some());
            // The title writes the first block: opened, told written.
            writing(view + 100, 13);
            assert!(!guards().protected.contains(first));
            BATCH_OPEN_IN_TEST.set(open_too);
            ask_guards_flush(&range);
            BATCH_OPEN_IN_TEST.set(false);
            assert_eq!(journal().covers(first, first + 3), open_too, "taken only when asked to");
            if open_too {
                assert!(guards().protected.contains(first), "guarded again by the batch");
                assert!(guards().clean.contains(first + 2), "the others stay clean");
            }
            ask_ahead_done();
            assert!(!journal().covers(first, first + 3));
        }
        title_memory_unmapping(view, 3 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        let _watch = crate::test_serial::watch();
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let _watch = crate::test_serial::watch();
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards().held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards().held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards().held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards();
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards().left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            let g = guards();
            assert!(holes.iter().all(|&block| !g.held.contains(block) && !g.absent.contains(block)));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let _watch = crate::test_serial::watch();
        let p = placeholder(3);
        let noted = |block: usize| {
            let g = guards();
            let block = p / BLOCK + block;
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        let _watch = crate::test_serial::watch();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges);
        let last = ReadSet::range_of(p / PAGE, p / PAGE + 4).get(p / PAGE + 1);
        ask_once_end();
        assert!(last.is_some_and(|last| last > copied), "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Two consumers of one submission's asking are answered from the
    /// journal, the kernel asked once; a write between them is seen at the
    /// latest by the next asking.
    #[test]
    fn two_consumers_of_one_asking_ask_the_kernel_once_and_a_write_between_is_seen_next() {
        let _watch = crate::test_serial::watch();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let (one, two) = (p / PAGE + 1, p / PAGE + 2);
        let has = |a: &(u64, Vec<(usize, u64)>), page: usize| a.1.iter().any(|e| e.0 == page);
        // SAFETY (all): committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        let ranges = [(p, p + 4 * PAGE)];
        ask_once(&ranges);
        let first = writes(p, p + 4 * PAGE, false).expect("watched");
        assert_eq!(ASK_KIND.with(|k| k.get()), Answer::Ahead as u8, "from the journal");
        unsafe { ((p + 2 * PAGE) as *mut u8).write_volatile(1) };
        let second = writes(p + PAGE, p + 3 * PAGE, false).expect("watched");
        assert_eq!(ASK_KIND.with(|k| k.get()), Answer::Ahead as u8, "the second consumer asks nothing");
        assert!(has(&first, one) && has(&second, one));
        ask_once_end();
        ask_once(&ranges);
        let next = writes(p, p + 4 * PAGE, false).expect("watched");
        assert!(has(&next, two), "seen by the next asking");
        ask_once_end();
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A flush's asking holds a range that lies alone, finds the page the
    /// title wrote, and lets `writes` answer from the journal; the asking
    /// ends with the flush.
    #[test]
    fn a_flush_asks_for_a_lone_range_and_keeps_the_answer() {
        let _watch = crate::test_serial::watch();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_flush(&[(p, p + 4 * PAGE)]);
        assert!(journal().covers(p / PAGE, p / PAGE + 4));
        assert!(ReadSet::range_of(p / PAGE, p / PAGE + 4).get(p / PAGE + 1).is_some());
        // Held already: nothing asked again, the numbers stay.
        let number = journal().ahead_asked;
        ask_flush(&[(p + PAGE, p + 2 * PAGE)]);
        assert_eq!(journal().ahead_asked, number);
        ask_ahead_done();
        assert!(!journal().covers(p / PAGE, p / PAGE + 4));
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        let _watch = crate::test_serial::watch();
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        let _watch = crate::test_serial::watch();
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    use super::test_books::{IN_BOOKS, books};

    /// A view the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`): a
    /// placeholder to the host. It is guarded in the books, on its own and
    /// as another view of a guarded page, so that both it and that view come
    /// clean; a write told of at it, or through the other view, is reported
    /// at both; and made a view of the host's, it and the other view count
    /// as written, and it is guarded as any view from then on.
    #[test]
    fn a_view_in_the_books_alone_is_guarded_there() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
            MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const SIZE: usize = 2 * BLOCK;
        books();
        // SAFETY: a fresh placeholder of two blocks, and a pagefile section
        // of two with one view of the host's.
        let (soft, section, real) = unsafe {
            let soft = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(soft, 0);
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            let real = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            assert_ne!(real, 0);
            (soft, section, real)
        };
        // As the runtime tells of them: the one in the books first known as
        // such, then told of as mapped.
        IN_BOOKS.lock().unwrap().push((soft, SIZE, 0));
        title_memory_remapped(soft, SIZE);
        crate::inplace::title_memory_view(soft, SIZE, section as usize, 0);
        title_memory_remapped(real, SIZE);
        crate::inplace::title_memory_view(real, SIZE, section as usize, 0);
        let blocks = |at: usize| vec![at / BLOCK, at / BLOCK + 1];
        let block = |at: usize, k: usize| vec![at / BLOCK + k];
        let none = Some(Vec::new());
        // Guarded in the books: told once, then clean, with the host never
        // asked to protect the placeholder (which it refuses).
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(soft, soft + SIZE), none);
        assert!(guards().absent.range(soft / BLOCK..soft / BLOCK + 2).next().is_none(), "there, as far as the title goes");
        // The view of the host's comes clean beside it.
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        assert!(!writable(real));
        // A write through the view of the host's: reported at both.
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((real + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 1)));
        assert_eq!(guard(real, real + SIZE), Some(block(real, 1)));
        assert_eq!(guard(soft, soft + SIZE), none);
        assert_eq!(guard(real, real + SIZE), none);
        // A write the runtime tells of at the view in its books (bytes
        // DirectStorage put into the pages): reported at both.
        writing(soft, BLOCK);
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        // The title's CPU touched it: the runtime maps it, read-write, and
        // tells. Both views count as written, whatever was written.
        // SAFETY: the placeholder takes a view of the section.
        let view = unsafe {
            MapViewOfFile3(section, GetCurrentProcess(), soft as *const _, 0, SIZE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0)
        };
        assert_eq!(view.Value as usize, soft);
        IN_BOOKS.lock().unwrap().retain(|view| view.0 != soft);
        title_memory_made_real(soft, SIZE);
        assert!(writable(soft));
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(real, real + SIZE), none);
        // A view as any other now: read-only by our hand, and a write
        // through it faults and is reported at both.
        assert!(!writable(soft));
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((soft + 8) as *mut u8).write_volatile(2) };
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        // SAFETY: the bytes went into the section's page.
        assert_eq!(unsafe { ((real + 8) as *const u8).read_volatile() }, 2);
        for at in [soft, real] {
            title_memory_remapped(at, SIZE);
            // SAFETY: our views.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ }) };
        }
        // SAFETY: the section's last reference.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        let _watch = crate::test_serial::watch();
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        let _watch = crate::test_serial::watch();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// `VICTORY_ADAPTIVE`: a view block written again and again is left
    /// open until the end of the submission, and still every write through
    /// either view of its page is told at the other; at the end it is
    /// guarded again and, unwritten, costs nothing.
    #[test]
    fn adaptive_a_write_through_an_alias_is_told_at_every_view() {
        let _watch = crate::test_serial::watch();
        crate::adapt::on_in_test();
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        let deferred = crate::adapt::deferred_count();
        for round in 0..4u8 {
            // SAFETY (all): a view, opened by the handler or left open.
            unsafe { ((two + 8) as *mut u8).write(round) };
            assert!(guard(two, two + BLOCK).is_some_and(|w| w.contains(&page(two))), "round {round}");
            assert!(guard(one, one + BLOCK).is_some_and(|w| w.contains(&page(one))), "round {round}: the alias");
        }
        assert!(crate::adapt::deferred_count() > deferred, "its guard was left for the end");
        unsafe { ((two + 16) as *mut u8).write(9) };
        assert!(guard(one, one + BLOCK).is_some_and(|w| w.contains(&page(one))));
        unsafe { ((one + 24) as *mut u8).write(9) };
        assert!(guard(two, two + BLOCK).is_some_and(|w| w.contains(&page(two))));
        rearm_deferred();
        for view in [one, two] {
            guard(view, view + BLOCK);
        }
        assert!(!writable(one) && !writable(two), "guarded again");
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(Vec::new()), "nothing written: nothing told");
        }
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let _watch = crate::test_serial::watch();
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let _watch = crate::test_serial::watch();
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block written again soon after it rested ([`hot`]) rests longer: no
    /// fault for its writes meanwhile, told as written at each asking, at
    /// every view, and guarded again when that is over.
    #[test]
    fn a_block_written_again_and_again_rests_longer() {
        let _watch = crate::test_serial::watch();
        const KEEP: std::time::Duration = std::time::Duration::from_millis(300);
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        HOT_IN_TEST.set(KEEP);
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // (Not opened lately as far as the guards know: another test's
        // memory may have been at the address.)
        guards().opened.remove(&(two / BLOCK));
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        // The first time: guarded again at the next asking (no rest here).
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert!(!writable(two));
        // Written again: it rests.
        unsafe { ((two + 8) as *mut u8).write(2) };
        for _ in 0..3 {
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "the other view is not clean while it rests");
            assert!(writable(two) && !writable(one), "no fault for the next write");
            unsafe { ((two + 8) as *mut u8).write(3) };
        }
        std::thread::sleep(KEEP + std::time::Duration::from_millis(50));
        HOT_IN_TEST.set(std::time::Duration::ZERO);
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let _watch = crate::test_serial::watch();
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
        crate::title_memory_section_gone(section);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        let _watch = crate::test_serial::watch();
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
        crate::title_memory_section_gone(section);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        let _watch = crate::test_serial::watch();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        let _watch = crate::test_serial::watch();
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        let (mut set, mut other) = (Blocks::new(), BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round % 64 == 0 {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        let _watch = crate::test_serial::watch();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let _watch = crate::test_serial::watch();
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let _watch = crate::test_serial::watch();
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        let _watch = crate::test_serial::watch();
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let _watch = crate::test_serial::watch();
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let _watch = crate::test_serial::watch();
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// The tests above whose writes fault, with faults that take no lock
    /// (`VICTORY_FAULT_UNLOCKED`): every asking says what it said. (Not
    /// `what_the_kernel_writes_through_is_not_guarded_for_another_view` nor
    /// `a_range_that_begins_in_an_unmapped_block_is_guarded`: run this late,
    /// while the tests of many askers change mappings, their first asking
    /// meets another test's change at an address used again now and then:
    /// 4 and 1 of 100 runs failed so, and with every fault under the lock
    /// 2 and 0.)
    #[test]
    fn faults_that_take_no_lock_tell_the_same() {
        let _watch = crate::test_serial::watch();
        UNLOCKED_IN_TEST.set(true);
        a_write_through_another_view_is_reported_at_the_guarded_one();
        a_write_is_reported_at_every_checked_view();
        a_write_opens_the_view_it_goes_through();
        a_block_just_written_rests();
        what_the_title_puts_in_beside_a_guard_is_told();
        stores_and_copies_of_the_title_leave_the_guard();
        bits_go_at_every_view();
        a_page_of_many_views_is_guarded_one_view_at_a_time();
        UNLOCKED_IN_TEST.set(false);
    }

    /// A fault that takes no lock opens the view it came through, and tells
    /// the page's other views as written: by their bits at once, and at
    /// every asking until the next holder of the guards' lock has settled
    /// it, which leaves no bit of it behind. Neither view is guarded again
    /// before that.
    #[test]
    fn a_fault_that_takes_no_lock_is_settled_by_the_next_holder() {
        let _watch = crate::test_serial::watch();
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK));
        UNLOCKED_IN_TEST.set(true);
        // SAFETY: a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        UNLOCKED_IN_TEST.set(false);
        assert!(writable(two) && !writable(one));
        assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
        {
            // Settled by whoever took the lock first: this, or another
            // test's thread.
            let g = guards();
            assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
            assert!(!g.protected.contains(block(two)) && !g.clean.contains(block(two)) && !g.clean.contains(block(one)));
            assert!(g.protected.contains(block(one)) && !PROTECTED.any(block(two), block(two) + 1));
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What the holders of the lock do with a block a fault is opening
    /// without it, before that is settled: it is told as written and left as
    /// it is, and another view of its page is not counted read-only for it,
    /// nor noted clean or published. Settled, all is as after a fault.
    #[test]
    fn an_unsettled_block_is_told_and_left_alone() {
        let _watch = crate::test_serial::watch();
        use std::sync::atomic::Ordering::SeqCst;
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        // As the fault does it, up to where it changes the protection.
        assert!(!OPENING.swap_on(block(two)));
        for view in [one, two] {
            BESIDE.set(block(view));
            PUBLISHED.clear(block(view));
        }
        TOLD.set(block(one));
        for _ in 0..2 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
            assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
            assert!(writes(one, one + BLOCK, true).is_some() && !published(one, one + BLOCK));
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK));
            assert!(!writable(two) && !writable(one), "nothing changed");
        }
        assert!(!protect_alias(&mut guards(), block(two)), "being opened: no guard for another view");
        // The rest of the fault: the view is writable, and the next holder of
        // the lock settles it.
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { windows_sys::Win32::System::Memory::VirtualProtect(two as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        {
            let mut opened = OPENED.lock().unwrap();
            opened.push(Opened { block: block(two), at: std::time::Instant::now(), others: vec![block(one)], hot: None });
            TO_SETTLE.store(opened.len(), SeqCst);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// Threads write the same guarded blocks at once, through both views of
    /// their pages, most with faults that take no lock: one opens a block, the
    /// others go on behind it, and the asking at each view after the writes
    /// tells them.
    #[test]
    fn faults_at_once_on_one_block_all_go_on() {
        let _watch = crate::test_serial::watch();
        const THREADS: usize = 8;
        const ROUNDS: usize = 100;
        let (section, one, two) = two_views(2 * BLOCK);
        let barrier = std::sync::Barrier::new(THREADS + 1);
        let mut missed = None;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let barrier = &barrier;
                s.spawn(move || {
                    UNLOCKED_IN_TEST.set(t % 4 != 3);
                    for round in 0..ROUNDS {
                        barrier.wait();
                        let view = if (round + t) % 3 == 0 { two } else { one };
                        // SAFETY: a word of a view, this thread's own.
                        unsafe { ((view + round % 2 * BLOCK + t * 8) as *mut u64).write_volatile(round as u64) };
                        barrier.wait();
                    }
                });
            }
            let mut last = [[0u64; 2]; 2];
            for round in 0..ROUNDS {
                barrier.wait();
                barrier.wait();
                let k = round % 2;
                for (v, view) in [one, two].into_iter().enumerate() {
                    let (now, written) = writes(view, view + 2 * BLOCK, true).expect("a view");
                    let number = written.iter().find(|w| w.0 == view / PAGE + k).map_or(0, |w| w.1);
                    // (Not asserted here: the writers would wait at the
                    // barrier for good.)
                    if number <= last[v][k] && missed.is_none() {
                        missed = Some(format!("round {round}, view {v}: {number} is not after {}", last[v][k]));
                    }
                    last[v] = [now; 2];
                }
            }
        });
        assert_eq!(missed, None);
        drop_views(section, &[one, two], 2 * BLOCK);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        let _watch = crate::test_serial::watch();
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        let _watch = crate::test_serial::watch();
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(0, 0);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(50, 0);
        writes_to_views_are_not_lost::<3>(50, 0);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VICTORY_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        writes_to_views_are_not_lost::<3>(0, 0);
    }

    /// The same with write faults that take no lock (`VICTORY_FAULT_UNLOCKED`):
    /// on every thread, and on half of them while the others take it, of one
    /// view and of three, resting and not.
    #[test]
    fn no_write_is_lost_when_faults_take_no_lock() {
        let _watch = crate::test_serial::watch();
        const ALL: u32 = u32::MAX;
        const HALF: u32 = 0x5555_5555;
        writes_to_views_are_not_lost::<1>(0, ALL);
        writes_to_views_are_not_lost::<3>(0, ALL);
        writes_to_views_are_not_lost::<3>(0, HALF);
        writes_to_views_are_not_lost::<1>(50, HALF);
        writes_to_views_are_not_lost::<3>(50, ALL);
    }

    /// `unlocked`: a bit for each writing thread whose faults take no lock;
    /// the one that maps a view and writes it has the top bit.
    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64, unlocked: u32) {
        let rest = std::time::Duration::from_micros(rest);
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> 31 != 0);
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> t & 1 != 0);
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        let _watch = crate::test_serial::watch();
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    to as *const _,
                                    (block * PAGE) as u64,
                                    PAGE,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                );
                                assert_eq!(view.Value as usize, to);
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// The two tests around, with write faults that take no lock.
    #[test]
    fn bits_and_holes_with_faults_that_take_no_lock() {
        let _watch = crate::test_serial::watch();
        super::UNLOCKED_IN_TEST.set(true);
        bits_go_with_the_guard();
        holes_are_known_until_the_runtime_tells();
        super::UNLOCKED_IN_TEST.set(false);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        let _watch = crate::test_serial::watch();
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        let _watch = crate::test_serial::watch();
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
        // Cleared by ranges, whatever lies beside them; to the end of all.
        BITS.clear_all(310, 400);
        assert!(!BITS.any(310, 400) && BITS.all(300, 310) && BITS.all(400, 511) && BITS.all(512, 700));
        BITS.clear_all(65535, 65536);
        assert!(!BITS.any(65535, 65536) && BITS.all(65536, 65538));
        BITS.clear_all(0, usize::MAX);
        assert!(!BITS.any(0, 1 << 31));
        assert!(!BITS.swap_on(70) && BITS.swap_on(70) && BITS.all(70, 71));
    }

    /// Parts that were never found written, or written by an older asking,
    /// do not make a dirty page's runs wider; a whole-page write with the
    /// parts forgotten is a whole page.
    #[test]
    fn dirty_mask_names_only_the_parts_an_asking_found_written() {
        let mut stamps = [0u64; super::PARTS];
        assert_eq!(super::dirty_mask(&stamps, 9), 0);
        stamps[0] = 7;
        stamps[5] = 9;
        stamps[15] = 11;
        assert_eq!(super::dirty_mask(&stamps, 9), 1 << 5);
        assert_eq!(super::dirty_mask(&stamps, 7), 1);
        stamps.fill(9);
        assert_eq!(super::dirty_mask(&stamps, 9), super::WHOLE);
    }

    /// A consumer that keeps its asking sees only pages written since: the
    /// buckets of old askings are gone, and a rewrite of an old page is due
    /// at its new asking's parts only. The pure core of `dirty_pages`.
    #[test]
    fn dirty_pages_are_only_those_written_since_the_callers_asking() {
        use super::WHOLE;
        let mut written = std::collections::BTreeMap::new();
        let mut buckets = std::collections::BTreeMap::new();
        // Ten pages written long ago, and a few new ones: only the latter
        // are handed out, without walking the old pages at all.
        for page in 1..=10 {
            written.insert(page, 4);
        }
        buckets.insert(4, vec![(1, WHOLE), (2, 0b1), (3, WHOLE)]);
        assert!(super::dirty_from(std::collections::BTreeMap::new(), |p| written.get(&p).copied(), 4).is_empty());
        written.insert(2, 7);
        written.insert(11, 6);
        written.insert(12, 8);
        buckets.insert(6, vec![(11, 0b11)]);
        buckets.insert(8, vec![(2, 0b100), (12, WHOLE)]);
        // Both parts of page 2 were written after the cursor: the old
        // bucket's part is kept too, not just the newer one. Page 11 is new.
        assert_eq!(super::dirty_from(buckets.clone(), |p| written.get(&p).copied(), 4), vec![(2, 0b101), (11, 0b11), (12, WHOLE)]);
        // The next call, with the cursor advanced, sees only what came after.
        let later = buckets.split_off(&7);
        assert_eq!(super::dirty_from(later, |p| written.get(&p).copied(), 6), vec![(2, 0b100), (12, WHOLE)]);
    }

    /// A note puts the parts that asking found into that asking's bucket, so
    /// the consumer can take only the askings after its cursor.
    #[test]
    fn a_note_names_the_parts_of_its_own_asking() {
        let _watch = crate::test_serial::watch();
        use super::{BTreeMap, Pages, WHOLE};
        let mut j = Pages::new();
        let mut dirty: BTreeMap<u64, Vec<(usize, u16)>> = BTreeMap::new();
        for (page, parts, at) in [(7, WHOLE, 3), (7, 0b1, 5), (9, 0b100, 5)] {
            let (_, mask) = j.note(page, parts, at);
            dirty.entry(at).or_default().push((page, mask));
        }
        assert_eq!(dirty.get(&3), Some(&vec![(7, WHOLE)]));
        assert_eq!(dirty.get(&5), Some(&vec![(7, 0b1), (9, 0b100)]));
        let found = super::dirty_from(dirty.split_off(&4), |page| j.written.get(&page).copied(), 3);
        assert_eq!(found, vec![(7, 0b1), (9, 0b100)]);
    }

    /// The shard of a page, the shards a range touches and the runs it is
    /// read in agree: every page of a range is in the run of its own shard,
    /// in order, and the mask names exactly those shards.
    #[test]
    fn shards_of_ranges() {
        use super::{CHUNK, mask_range, runs, shard_of};
        for n in [1usize, 2, 3, 8, 64] {
            for (first, last) in [(0, 0), (5, 6), (0, CHUNK), (3, CHUNK + 1), (CHUNK - 1, 3 * CHUNK + 2), (7, 70 * CHUNK), (1000, 1000 + 9 * CHUNK)] {
                let mut next = first;
                let mut mask = 0u64;
                for (shard, lo, hi) in runs(first, last, n) {
                    assert_eq!(lo, next);
                    assert!(lo < hi && hi <= last);
                    assert!((lo..hi).all(|p| shard_of(p, n) == shard));
                    mask |= 1 << shard;
                    next = hi;
                }
                assert_eq!(next.max(first), if first < last { last } else { first });
                assert_eq!(mask, mask_range(first, last, n), "n {n} range {first}..{last}");
            }
        }
        // Neighbouring runs of a chunk land in different shards, and the
        // mapping spreads a heap over all of them.
        assert_ne!(shard_of(0, 64), shard_of(CHUNK, 64));
        assert_eq!(shard_of(5, 1), 0);
        assert_eq!((0..64 * CHUNK).map(|p| shard_of(p, 64)).collect::<std::collections::BTreeSet<_>>().len(), 64);
    }
}
