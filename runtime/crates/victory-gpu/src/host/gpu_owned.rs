//! GPU-resident pieces (`VICTORY_GPU_RESIDENT=1` or `2`, off by default;
//! read once).
//!
//! RUNTIME SWITCH `VICTORY_GPU_RESIDENT`: `1` turns it on; `2` also takes
//! blocks of view memory the ordinary guards hold read-only
//! ([`crate::watch::lazy_guard_why`]); anything else (or unset) leaves every
//! path as before. Needs the relay (the landing thread).
//!
//! What it does: a 64 KiB piece of a copy in the card's memory that a
//! shader wrote (the compare after a flight flagged it) is not fetched. The
//! piece becomes owned by the card: its title block is made no-access with
//! the guard of [`crate::watch::lazy_guard_why`], it leaves every later compare
//! of its copy (no hashing on the card, no flag read back) and every later
//! landing (no fetch over PCIe, no merge). The card's side is the only
//! current copy of those bytes.
//!
//! The first CPU access to the block, the title's (a fault in the handler of
//! [`crate::watch`]) or the runtime's (the readers that ask
//! [`super::lazy_land::ensure`]), fetches the piece with the fetch of the
//! lazy landing (`Host::fetch_lazy`: behind every send on the drawing
//! queue, then the same three-way merge an ordinary landing makes), puts the
//! protection back and demotes the block for good: it goes the ordinary way
//! from then on (compared, fetched, merged at each landing) and is never
//! owned again, so a block the CPU uses is fetched once, not again and again.
//! Only freeing or remapping the title memory clears that mark.
//!
//! States of a block, in [`Book`]: `Owned` -> (fault or runtime read)
//! `Fetching` -> (merged) `Demoted`. A failed fetch goes back to `Owned`
//! with the guard still on. A copy going away has its pieces fetched by the
//! landing thread and its blocks forgotten (not demoted).
//!
//! Which pieces: the copy's part of one title block (the whole block is
//! guarded), of a copy in the card's memory of any size, with a CPU side,
//! not placed on title memory, shown at one view only (no other address
//! could bypass the guard), and not guarded by a held piece of the lazy
//! landing. Taking a block is never wrong, only perhaps useless: the copy's
//! other users, a neighbour's bytes in the same block, a refresh of an
//! unwatched copy, a small buffer the title reads back, all reach the block
//! by a fault or a runtime read, which fetches and demotes it once. (Run
//! 599 took 32 blocks against 630 refusals a frame with the first rule:
//! whole blocks of copies over 256 KiB of watched memory only.)
//!
//! A fetched owned piece is merged against no send (its fence is
//! `u64::MAX`): every byte sent before the fetch is on the card (the fetch
//! runs behind every send), no send of its block can happen while it is
//! owned (a refresh that reads it fetches it first), and the bytes still to
//! go up are left to the title as in any merge. So no note of a send is
//! kept for it ([`lazy_land::held_oldest`]).
//!
//! With `VICTORY_LAND_LAZY` too: an owned piece is a held piece of that
//! table and is never given back by its age or size valves; what this rule
//! owns it decides. Pieces it does not take go the lazy way.
//!
//! How a picture could break: as with the lazy landing's fault rule, a read
//! of the block that reaches no handler of ours (another view the record of
//! views does not know) would see older bytes; such blocks are not taken.
//! A copy declared by two submissions in the air: the later landing of an
//! owned piece is dropped, the card holds those bytes or newer ones and any
//! fetch runs behind every send.
//!
//! With `VICTORY_GPU_RESIDENT_WHO=1` ([`super::gpu_who`], a census of who
//! touches owned blocks) two refusals are taken too, for more samples:
//! - a guarded view block (as level 2 takes it);
//! - a block whose pages other views show (up to `watch::MANY_VIEWS`):
//!   after the piece is held, every other view's block is guarded no-access
//!   as well and noted as an alias of the block ([`alias_primary`]). A
//!   fault on an alias fetches the block's piece; a runtime read of an alias
//!   asks for it the same way ([`alias_ranges`]); the fetch releases every
//!   alias ([`release_aliases`]). If one other view cannot be guarded, the
//!   piece is fetched at once (nothing is left behind an unguarded view).
//!   Between the piece being held and the other views being guarded, a read
//!   through them sees the bytes from before the flight, as it would before
//!   any landing of that flight. Views the record of views does not know
//!   stay unguarded, as with a single view.
//!
//! Ported from the Whiplash NVIDIA fork (GPL-3.0): crates/victory-gpu/src/gpu_owned.rs
//! (adapted to this tree's guards, fetch and landing; no code of the title or
//! of any SDK).

// Lock order: BOOK is a leaf. It is taken under lazy_land's TABLE (from
// `Table::remove`) and nothing is taken under it.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::lazy_land;

/// Ownership step: one guarded block of title memory, one piece of the
/// card's compare.
pub(crate) const BLOCK: usize = crate::watch::BLOCK;

/// The first rule's size floor, kept for the frame line's count of what
/// the wider rule takes beyond it.
const OLD_MIN_COPY: u64 = 256 << 10;

/// The level asked for: 0 off, 1 on, 2 on and taking guarded view blocks.
/// Only with the relay (ownership is taken at its landing) and never with
/// `VICTORY_UPCHECK`.
pub(crate) fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let asked = parse(std::env::var_os("VICTORY_GPU_RESIDENT").as_deref());
        let level = if asked > 0 && super::relay() && !super::upcheck::on() { asked } else { 0 };
        if level > 0 {
            tracing::info!(level, "GPU-resident pieces on (VICTORY_GPU_RESIDENT)");
        } else if asked > 0 {
            tracing::warn!("VICTORY_GPU_RESIDENT asked for, but the relay is off or VICTORY_UPCHECK is on: nothing taken");
        }
        level
    })
}

/// Whether the rule is on (any level).
pub(crate) fn enabled() -> bool {
    level() > 0
}

/// The parse used by [`level`], pure for the tests.
fn parse(v: Option<&std::ffi::OsStr>) -> u8 {
    match v {
        Some(v) if v == "1" => 1,
        Some(v) if v == "2" => 2,
        _ => 0,
    }
}

/// What one block is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum State {
    /// The card's side is the only current copy; the title block is guarded.
    Owned,
    /// A fault or a runtime read is fetching it.
    Fetching,
    /// Fetched once: it goes the ordinary way for good.
    Demoted,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    state: State,
    /// Id of the copy whose card side holds the bytes.
    owner: u64,
    bytes: u64,
}

/// The blocks this rule has taken or demoted, by block number (title
/// address / [`BLOCK`]). Pure bookkeeping: no protection, no card.
#[derive(Debug)]
pub(crate) struct Book {
    blocks: BTreeMap<usize, Entry>,
    /// Blocks `Owned` or `Fetching`, and their bytes.
    live: u64,
    live_bytes: u64,
}

impl Book {
    pub(crate) const fn new() -> Self {
        Self { blocks: BTreeMap::new(), live: 0, live_bytes: 0 }
    }

    /// Takes `block` for `owner`. False if the block is known in any state:
    /// owned already, being fetched, or demoted (never owned again).
    pub(crate) fn own(&mut self, block: usize, owner: u64, bytes: u64) -> bool {
        if self.blocks.contains_key(&block) {
            return false;
        }
        self.blocks.insert(block, Entry { state: State::Owned, owner, bytes });
        self.live += 1;
        self.live_bytes += bytes;
        true
    }

    /// Gives back an ownership taken by [`Book::own`] whose guard could not
    /// be made: as if it had never been taken (not demoted).
    pub(crate) fn cancel(&mut self, block: usize, owner: u64) {
        if self.blocks.get(&block).is_some_and(|e| e.state == State::Owned && e.owner == owner) {
            let e = self.blocks.remove(&block).expect("looked up");
            self.live -= 1;
            self.live_bytes -= e.bytes;
        }
    }

    /// A fetch of the block begins. False unless it was `Owned`.
    pub(crate) fn fetching(&mut self, block: usize) -> bool {
        match self.blocks.get_mut(&block) {
            Some(e) if e.state == State::Owned => {
                e.state = State::Fetching;
                true
            }
            _ => false,
        }
    }

    /// A fetch failed: the block is still guarded and still the card's.
    pub(crate) fn unfetching(&mut self, block: usize) {
        if let Some(e) = self.blocks.get_mut(&block)
            && e.state == State::Fetching
        {
            e.state = State::Owned;
        }
    }

    /// The block's bytes are in title memory: demoted for good. Its bytes
    /// if it was owned or being fetched, `None` otherwise.
    pub(crate) fn fetched(&mut self, block: usize) -> Option<u64> {
        let e = self.blocks.get_mut(&block)?;
        if e.state == State::Demoted {
            return None;
        }
        e.state = State::Demoted;
        self.live -= 1;
        self.live_bytes -= e.bytes;
        Some(e.bytes)
    }

    /// Title memory of blocks `[first, last)` is gone or remapped: nothing
    /// of it is known any more, demoted or not. The live blocks dropped.
    pub(crate) fn forget(&mut self, first: usize, last: usize) -> u64 {
        if first >= last {
            return 0;
        }
        let gone: Vec<usize> = self.blocks.range(first..last).map(|(&b, _)| b).collect();
        let mut live = 0;
        for b in gone {
            let e = self.blocks.remove(&b).expect("just listed");
            if e.state != State::Demoted {
                self.live -= 1;
                self.live_bytes -= e.bytes;
                live += 1;
            }
        }
        live
    }

    /// Forgets one block if `owner` holds it (its copy went away).
    pub(crate) fn forget_of(&mut self, block: usize, owner: u64) {
        if self.blocks.get(&block).is_some_and(|e| e.owner == owner) {
            self.forget(block, block + 1);
        }
    }

    pub(crate) fn state(&self, block: usize) -> Option<State> {
        self.blocks.get(&block).map(|e| e.state)
    }

    /// Whether `owner`'s card side holds the block's current bytes.
    pub(crate) fn holds(&self, block: usize, owner: u64) -> bool {
        self.blocks.get(&block).is_some_and(|e| e.state != State::Demoted && e.owner == owner)
    }

    pub(crate) fn live(&self) -> (u64, u64) {
        (self.live, self.live_bytes)
    }

    /// `[from, to)` (offsets of a copy of memory from `start` on) without
    /// the blocks `owner` holds, and how many such pieces were cut.
    pub(crate) fn cut(&self, owner: u64, start: usize, from: usize, to: usize) -> (Vec<(usize, usize)>, u64) {
        let mut out = Vec::new();
        let mut cut = 0;
        if from >= to {
            return (out, 0);
        }
        let (first, last) = ((start + from) / BLOCK, (start + to - 1) / BLOCK + 1);
        let mut at = from;
        for (&b, e) in self.blocks.range(first..last) {
            if e.state == State::Demoted || e.owner != owner {
                continue;
            }
            let (lo, hi) = ((b * BLOCK).saturating_sub(start).max(from), ((b + 1) * BLOCK - start).min(to));
            if lo > at {
                out.push((at, lo));
            }
            at = at.max(hi);
            cut += 1;
        }
        if at < to {
            out.push((at, to));
        }
        (out, cut)
    }
}

static BOOK: Mutex<Book> = Mutex::new(Book::new());
/// Blocks `Owned` or `Fetching`, for the lock-free look first.
static LIVE: AtomicU64 = AtomicU64::new(0);
/// Whether the book has anything at all (demoted blocks included), for the
/// look on freed memory.
static KNOWN: AtomicU64 = AtomicU64::new(0);

fn book() -> std::sync::MutexGuard<'static, Book> {
    BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

fn publish(book: &Book) {
    LIVE.store(book.live().0, Ordering::Release);
    KNOWN.store(book.blocks.len() as u64, Ordering::Release);
}

/// Counts since the last frame line: 0 blocks taken, 1 blocks demoted,
/// 2 title read faults, 3 title write faults, 4 fetches, 5 bytes fetched,
/// 6 pieces left out of compares (hashes and flags not made), 7 pieces of
/// landings not fetched, 8 their bytes, 9 blocks given back by a copy
/// going away or freed memory, 10 pieces not taken (not eligible or no
/// guard), 11 runtime fetches.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// Blocks demoted since the start (the frame line's total).
static DEMOTED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Why a flagged piece was not taken, since the last frame line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// The copy has no card side.
    NoCard,
    /// The copy has no CPU side to merge into.
    NoCpuSide,
    /// The copy is placed on title memory (no fetch of its own).
    Placed,
    /// The pages are shown at more than one view.
    Views,
    /// The block was fetched once already (never taken again).
    Demoted,
    /// Another copy owns the block.
    OtherOwner,
    /// A held piece of the lazy landing guards the block.
    Lazy,
    /// The ordinary guards hold the block read-only (level 1, or not clean,
    /// or other views made read-only for it).
    Guarded,
    /// Known uncommitted, the kernel or the runtime changing it, not
    /// committed read-write or read-only, or the protection refused.
    NoGuard,
}

const REFUSALS: usize = 9;
static REFUSED: [AtomicU64; REFUSALS] = [const { AtomicU64::new(0) }; REFUSALS];

/// Taken, that the first rule refused: 0 part of a block (the copy does not
/// hold it whole), 1 copies of 256 KiB or less, 2 memory not known watched,
/// 3 guarded view blocks (level 2).
static WIDER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn refuse(why: Refused) -> bool {
    REFUSED[why as usize].fetch_add(1, Ordering::Relaxed);
    add(10, 1);
    false
}

/// The copy's part `[lo, hi)` of the block holding offset `at`, for a copy
/// of `len` bytes of memory from `start` on.
fn block_part(start: usize, len: usize, at: usize) -> (usize, usize) {
    let block = (start + at) / BLOCK;
    let lo = (block * BLOCK).max(start) - start;
    let hi = ((block + 1) * BLOCK).min(start + len) - start;
    (lo, hi)
}

fn add(which: usize, n: u64) {
    STATS[which].fetch_add(n, Ordering::Relaxed);
}

/// Whether any block is owned now (lock-free).
pub(crate) fn any() -> bool {
    LIVE.load(Ordering::Acquire) != 0
}

/// `spans` (title addresses `[from, to)` of `shadow`) without the blocks it
/// owns; counts the pieces left out as hashes not made. `None`: nothing cut.
pub(crate) fn cut(shadow: &crate::shadow::Shadow, spans: &[(usize, usize)]) -> Option<Vec<(usize, usize)>> {
    if !any() {
        return None;
    }
    let book = book();
    let mut out = Vec::with_capacity(spans.len());
    let mut cut = 0;
    for &(a, b) in spans {
        // (Title addresses are offsets of memory from 0 on.)
        let (parts, n) = book.cut(shadow.id(), 0, a, b);
        out.extend(parts);
        cut += n;
    }
    drop(book);
    if cut == 0 {
        return None;
    }
    add(6, cut);
    Some(out)
}

/// Whether the piece at offset `lo` of `shadow` is owned by it: a landing
/// leaves it in the card (counted as a fetch not made).
pub(crate) fn skip_landing(shadow: &crate::shadow::Shadow, lo: usize, hi: usize) -> bool {
    if !any() {
        return false;
    }
    let block = (shadow.span().0 as usize + lo) / BLOCK;
    if !book().holds(block, shadow.id()) {
        return false;
    }
    add(7, 1);
    add(8, (hi - lo) as u64);
    true
}

/// A landing found the piece `[lo, hi)` of `shadow` written by its flight.
/// Takes the copy's part of its block for the card instead of fetching it;
/// false if the block cannot be taken (the caller fetches as before), with
/// the reason counted.
pub(crate) fn try_own(shadow: &std::sync::Arc<crate::shadow::Shadow>, lo: usize, hi: usize) -> bool {
    let level = level();
    if level == 0 || lo >= hi {
        return false;
    }
    let (start, len) = (shadow.span().0 as usize, shadow.span().1 as usize);
    let (plo, phi) = block_part(start, len, lo);
    if !shadow.carded() {
        return refuse(Refused::NoCard);
    }
    if shadow.cpu_less() {
        return refuse(Refused::NoCpuSide);
    }
    if shadow.is_placed() {
        return refuse(Refused::Placed);
    }
    // (Views are recorded by whole 64 KiB pages: ask at the block's start.)
    let block = (start + plo) / BLOCK;
    let views = crate::inplace::pages_of(block * BLOCK);
    let others: Vec<usize> = views.iter().map(|&v| v / BLOCK).filter(|&b| b != block).collect();
    let who = super::gpu_who::on();
    if !others.is_empty() && (!who || views.len() > crate::watch::MANY_VIEWS) {
        return refuse(Refused::Views);
    }
    {
        let mut book = book();
        match book.state(block) {
            Some(State::Demoted) => return refuse(Refused::Demoted),
            Some(_) if !book.holds(block, shadow.id()) => return refuse(Refused::OtherOwner),
            // Taken already by this copy (a landing of two flights).
            Some(_) => return false,
            None => {}
        }
        book.own(block, shadow.id(), (phi - plo) as u64);
        publish(&book);
    }
    let guarded = crate::watch::guarded(start + plo, start + phi);
    let piece = lazy_land::Piece {
        shadow: shadow.clone(),
        lo: plo,
        hi: phi,
        // Merged against no send: see the module's note.
        fence: u64::MAX,
        title: start + plo,
        since: crate::frame::current(),
        destroyed: false,
        claimed: false,
        owned: true,
    };
    crate::watch::install();
    let done = lazy_land::defer_why(piece, level >= 2 || who, !others.is_empty());
    if done.is_ok() && !others.is_empty() {
        // Every other view guarded too, noted first so that a fault on one
        // finds the block. One that cannot be: the piece comes down now.
        add_aliases(block, &others);
        let all = others.iter().all(|&o| crate::watch::lazy_guard_why(o * BLOCK, BLOCK, true, true).is_ok());
        if !all {
            lazy_land::ensure(start + plo, phi - plo);
            release_aliases();
            REFUSED[Refused::Views as usize].fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    if done.is_ok() {
        add(0, 1);
        if phi - plo < BLOCK {
            WIDER[0].fetch_add(1, Ordering::Relaxed);
        }
        if len as u64 <= OLD_MIN_COPY {
            WIDER[1].fetch_add(1, Ordering::Relaxed);
        }
        if !shadow.watch_known() {
            WIDER[2].fetch_add(1, Ordering::Relaxed);
        }
        if guarded {
            WIDER[3].fetch_add(1, Ordering::Relaxed);
        }
        return true;
    }
    let mut book = book();
    book.cancel(block, shadow.id());
    publish(&book);
    drop(book);
    use crate::watch::GuardRefused as G;
    refuse(match done {
        Err(lazy_land::DeferRefused::Shares) | Err(lazy_land::DeferRefused::Guard(G::Held)) => Refused::Lazy,
        Err(lazy_land::DeferRefused::Guard(G::Guarded)) => Refused::Guarded,
        _ => Refused::NoGuard,
    })
}

/// A title fault at `at` (`write`: a store) on a guarded block: counted,
/// and true, if the block (or the block it is another view of) is owned.
/// The fetch itself is the lazy landing's.
pub(crate) fn fault(at: usize, write: bool) -> bool {
    if !any() {
        return false;
    }
    let block = alias_primary(at).unwrap_or(at) / BLOCK;
    if book().state(block).is_some_and(|s| s != State::Demoted) {
        add(if write { 3 } else { 2 }, 1);
        return true;
    }
    false
}

/// Whether the part of `shadow` at offset `lo` is an owned block being
/// fetched now.
pub(crate) fn fetching_part(shadow: &crate::shadow::Shadow, lo: usize) -> bool {
    if !any() {
        return false;
    }
    let block = (shadow.span().0 as usize + lo) / BLOCK;
    let book = book();
    book.state(block) == Some(State::Fetching) && book.holds(block, shadow.id())
}

/// Other views of owned blocks (`VICTORY_GPU_RESIDENT_WHO`): alias block to
/// the owned block, the owned block to its aliases, and aliases whose guard
/// is to go (released outside the lazy table's lock, [`release_aliases`]).
#[derive(Default)]
struct Aliases {
    of: std::collections::HashMap<usize, usize>,
    by: std::collections::HashMap<usize, Vec<usize>>,
    gone: Vec<usize>,
}

static ALIASES: Mutex<Option<Aliases>> = Mutex::new(None);
static ALIAS_N: AtomicU64 = AtomicU64::new(0);

fn aliases() -> std::sync::MutexGuard<'static, Option<Aliases>> {
    ALIASES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether any other view of an owned block is guarded (lock-free).
pub(crate) fn aliases_any() -> bool {
    ALIAS_N.load(Ordering::Acquire) != 0
}

/// The address in its owned block of `at`, if `at` is in another view of it.
pub(crate) fn alias_primary(at: usize) -> Option<usize> {
    if !aliases_any() {
        return None;
    }
    let a = aliases();
    let primary = *a.as_ref()?.of.get(&(at / BLOCK))?;
    Some(primary * BLOCK + at % BLOCK)
}

/// The owned blocks (title address, bytes) that `[at, at + len)` shows
/// through other views.
pub(crate) fn alias_ranges(at: usize, len: usize) -> Vec<(usize, usize)> {
    if !aliases_any() || len == 0 {
        return Vec::new();
    }
    let a = aliases();
    let Some(a) = a.as_ref() else {
        return Vec::new();
    };
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut out: Vec<(usize, usize)> = Vec::new();
    if last - first <= a.of.len() {
        for b in first..last {
            if let Some(&p) = a.of.get(&b) {
                out.push((p * BLOCK, BLOCK));
            }
        }
    } else {
        out.extend(a.of.iter().filter(|(b, _)| (first..last).contains(*b)).map(|(_, &p)| (p * BLOCK, BLOCK)));
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn add_aliases(primary: usize, others: &[usize]) {
    let mut a = aliases();
    let a = a.get_or_insert_with(Aliases::default);
    for &o in others {
        a.of.insert(o, primary);
    }
    a.by.entry(primary).or_default().extend_from_slice(others);
    ALIAS_N.store(a.of.len() as u64, Ordering::Release);
}

/// The aliases of `primary` go (their guards at the next
/// [`release_aliases`]).
fn drop_aliases(primary: usize) {
    if !aliases_any() {
        return;
    }
    let mut a = aliases();
    let Some(a) = a.as_mut() else { return };
    if let Some(others) = a.by.remove(&primary) {
        for o in others {
            a.of.remove(&o);
            a.gone.push(o);
        }
    }
    ALIAS_N.store(a.of.len() as u64, Ordering::Release);
}

/// Releases the guards of aliases whose block was fetched or forgotten.
/// Called with no lock of the lazy table held (the guards' lock is taken).
pub(crate) fn release_aliases() {
    let gone = {
        let mut a = aliases();
        match a.as_mut() {
            Some(a) if !a.gone.is_empty() => std::mem::take(&mut a.gone),
            _ => return,
        }
    };
    for b in gone {
        crate::watch::lazy_release(b * BLOCK, BLOCK);
    }
}

/// A fetch of an owned piece begins (it is claimed in the lazy table).
pub(crate) fn begin(piece: &lazy_land::Piece, runtime: bool) {
    if !piece.owned {
        return;
    }
    if book().fetching(piece.title / BLOCK) && runtime {
        add(11, 1);
    }
}

/// A fetch of an owned piece failed: it stays owned and guarded.
pub(crate) fn failed(piece: &lazy_land::Piece) {
    if piece.owned {
        book().unfetching(piece.title / BLOCK);
    }
}

/// An owned piece's bytes are in title memory (or its copy went away): it
/// leaves the card for good. Called as the piece leaves the lazy table.
pub(crate) fn fetched(piece: &lazy_land::Piece) {
    if !piece.owned {
        return;
    }
    let block = piece.title / BLOCK;
    drop_aliases(block);
    let mut book = book();
    if piece.destroyed {
        book.forget_of(block, piece.shadow.id());
        publish(&book);
        drop(book);
        add(9, 1);
        return;
    }
    let bytes = book.fetched(block);
    publish(&book);
    drop(book);
    if let Some(bytes) = bytes {
        add(1, 1);
        add(4, 1);
        add(5, bytes);
        DEMOTED_TOTAL.fetch_add(1, Ordering::Relaxed);
        // While owned, the piece was hashed by no compare: the copy's
        // hashes of it are older than its bytes. The next compare hashes
        // the whole copy first, as after a hash it skipped.
        piece.shadow.card_note_hash_skipped();
    }
}

/// Title memory `[at, at + len)` is freed, unmapped or remapped: what was
/// known of its blocks goes (a new allocation there starts clean).
pub(crate) fn forget(at: usize, len: usize) {
    if len == 0 || KNOWN.load(Ordering::Acquire) == 0 {
        return;
    }
    super::gpu_who::forget(at, len);
    if aliases_any() {
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        let primaries: Vec<usize> = {
            let mut a = aliases();
            let mut primaries = Vec::new();
            if let Some(a) = a.as_mut() {
                // Aliases in the range go; so do those of owned blocks in it.
                let hit: Vec<usize> = a.of.keys().copied().filter(|b| (first..last).contains(b)).collect();
                for b in hit {
                    if let Some(p) = a.of.remove(&b) {
                        if let Some(list) = a.by.get_mut(&p) {
                            list.retain(|&x| x != b);
                        }
                        a.gone.push(b);
                    }
                }
                primaries.extend(a.by.keys().copied().filter(|b| (first..last).contains(b)));
                ALIAS_N.store(a.of.len() as u64, Ordering::Release);
            }
            primaries
        };
        for p in primaries {
            drop_aliases(p);
        }
        release_aliases();
    }
    let mut book = book();
    let live = book.forget(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    publish(&book);
    drop(book);
    add(9, live);
}

/// The frame line, every report while the rule is on.
pub(crate) fn log(frames: f64) {
    if !enabled() {
        return;
    }
    let f = frames.max(1.0);
    let s: Vec<u64> = STATS.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let r: Vec<f64> = REFUSED.iter().map(|v| v.swap(0, Ordering::Relaxed) as f64 / f).collect();
    let w: Vec<f64> = WIDER.iter().map(|v| v.swap(0, Ordering::Relaxed) as f64 / f).collect();
    let (live, bytes) = book().live();
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "GPU-resident pieces (VICTORY_GPU_RESIDENT=1): owned {} pieces {:.1} MB, demoted {} in all ({} since last line); \
         per frame: taken {:.1}, faults {:.2} ({:.2} read, {:.2} write), runtime fetches {:.2}, fetches {:.2} {:.2} MB, \
         hashes avoided {:.0} pieces, readbacks avoided {:.1} pieces {:.2} MB; not taken {:.1} (no card side {:.1}, no CPU \
         side {:.1}, placed {:.1}, several views {:.1}, demoted before {:.1}, another copy's {:.1}, a lazy piece's {:.1}, \
         guarded view {:.1}, no guard {:.1}), given back {:.1}; taken beyond the first rule: part of a block {:.1}, copies \
         of 256 KiB or less {:.1}, not known watched {:.1}, guarded view {:.1} (level {})",
        live,
        mb(bytes as f64),
        DEMOTED_TOTAL.load(Ordering::Relaxed),
        s[1],
        s[0] as f64 / f,
        (s[2] + s[3]) as f64 / f,
        s[2] as f64 / f,
        s[3] as f64 / f,
        s[11] as f64 / f,
        s[4] as f64 / f,
        mb(s[5] as f64 / f),
        s[6] as f64 / f,
        s[7] as f64 / f,
        mb(s[8] as f64 / f),
        s[10] as f64 / f,
        r[0],
        r[1],
        r[2],
        r[3],
        r[4],
        r[5],
        r[6],
        r[7],
        r[8],
        s[9] as f64 / f,
        w[0],
        w[1],
        w[2],
        w[3],
        level(),
    );
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, Book, State, block_part, parse};

    #[test]
    fn only_the_exact_value_turns_it_on() {
        assert_eq!(parse(Some(std::ffi::OsStr::new("1"))), 1);
        assert_eq!(parse(Some(std::ffi::OsStr::new("2"))), 2);
        assert_eq!(parse(Some(std::ffi::OsStr::new("0"))), 0);
        assert_eq!(parse(Some(std::ffi::OsStr::new("3"))), 0);
        assert_eq!(parse(Some(std::ffi::OsStr::new("yes"))), 0);
        assert_eq!(parse(None), 0);
    }

    #[test]
    fn owned_fault_fetched_demoted_and_never_owned_again() {
        let mut book = Book::new();
        assert!(book.own(7, 1, BLOCK as u64));
        assert_eq!(book.state(7), Some(State::Owned));
        assert_eq!(book.live(), (1, BLOCK as u64));
        // Taken once only.
        assert!(!book.own(7, 1, BLOCK as u64));
        assert!(!book.own(7, 2, BLOCK as u64));
        // A fault's fetch.
        assert!(book.fetching(7));
        assert_eq!(book.state(7), Some(State::Fetching));
        assert!(!book.fetching(7), "a second fetch waits for the first, it does not start");
        assert!(book.holds(7, 1), "until merged the card's side is still the current one");
        assert_eq!(book.fetched(7), Some(BLOCK as u64));
        assert_eq!(book.state(7), Some(State::Demoted));
        assert_eq!(book.live(), (0, 0));
        assert!(!book.holds(7, 1));
        // Demoted for good: never owned again, never fetched again.
        assert!(!book.own(7, 1, BLOCK as u64));
        assert_eq!(book.fetched(7), None);
        assert!(!book.fetching(7));
        assert_eq!(book.state(7), Some(State::Demoted));
    }

    #[test]
    fn a_failed_fetch_leaves_the_block_owned() {
        let mut book = Book::new();
        assert!(book.own(3, 9, 100));
        assert!(book.fetching(3));
        book.unfetching(3);
        assert_eq!(book.state(3), Some(State::Owned));
        assert_eq!(book.live(), (1, 100));
        // A direct fetch (the landing thread's valve) demotes from Owned too.
        assert_eq!(book.fetched(3), Some(100));
        assert_eq!(book.state(3), Some(State::Demoted));
    }

    #[test]
    fn a_guard_not_made_gives_the_block_back_unmarked() {
        let mut book = Book::new();
        assert!(book.own(5, 1, 10));
        // Another copy cannot cancel it.
        book.cancel(5, 2);
        assert_eq!(book.state(5), Some(State::Owned));
        book.cancel(5, 1);
        assert_eq!(book.state(5), None);
        assert_eq!(book.live(), (0, 0));
        // Not demoted: it may be taken later.
        assert!(book.own(5, 1, 10));
        // A demoted block is not cancelled back to unknown.
        assert_eq!(book.fetched(5), Some(10));
        book.cancel(5, 1);
        assert_eq!(book.state(5), Some(State::Demoted));
    }

    #[test]
    fn freed_memory_forgets_owned_and_demoted_blocks() {
        let mut book = Book::new();
        assert!(book.own(10, 1, 1));
        assert!(book.own(11, 1, 1));
        assert!(book.own(12, 1, 1));
        assert!(book.own(20, 1, 1));
        assert_eq!(book.fetched(11), Some(1));
        assert_eq!(book.forget(10, 13), 2, "two live blocks dropped, the demoted one only forgotten");
        assert_eq!(book.live(), (1, 1));
        for b in 10..13 {
            assert_eq!(book.state(b), None);
        }
        // Recycled memory starts clean: it may be taken again.
        assert!(book.own(11, 4, 1));
        assert_eq!(book.state(20), Some(State::Owned));
        // A copy going away forgets only its own blocks.
        book.forget_of(20, 2);
        assert_eq!(book.state(20), Some(State::Owned));
        book.forget_of(20, 1);
        assert_eq!(book.state(20), None);
    }

    #[test]
    fn compares_leave_out_the_owners_blocks_only() {
        let mut book = Book::new();
        // A copy of memory from 0x1_0000_8000 (not block aligned) on.
        let start = 0x1_0000_8000usize;
        let b = |n: usize| start / BLOCK + n;
        assert!(book.own(b(1), 1, BLOCK as u64));
        assert!(book.own(b(2), 1, BLOCK as u64));
        assert!(book.own(b(4), 2, BLOCK as u64), "another copy's block");
        let (parts, cut) = book.cut(1, start, 0, 6 * BLOCK);
        let off = |n: usize| (start / BLOCK + n) * BLOCK - start;
        assert_eq!(parts, vec![(0, off(1)), (off(3), 6 * BLOCK)]);
        assert_eq!(cut, 2);
        // Block 4 is the other copy's: the owner compares it, the other
        // copy leaves it out.
        let (parts, cut) = book.cut(2, start, 0, 6 * BLOCK);
        assert_eq!(parts, vec![(0, off(4)), (off(5), 6 * BLOCK)]);
        assert_eq!(cut, 1);
        // A range inside an owned block is left out whole.
        let (parts, cut) = book.cut(1, start, off(1) + 16, off(1) + 32);
        assert!(parts.is_empty());
        assert_eq!(cut, 1);
        // A demoted block is compared again.
        assert_eq!(book.fetched(b(1)), Some(BLOCK as u64));
        let (parts, cut) = book.cut(1, start, 0, off(3));
        assert_eq!(parts, vec![(0, off(2))]);
        assert_eq!(cut, 1);
    }

    #[test]
    fn a_shader_write_to_a_demoted_block_goes_the_ordinary_way() {
        // After demotion, the compare of the block is made (not cut) and its
        // landing is not skipped; the block is never taken again, so the
        // landing fetches and merges it as any other piece.
        let mut book = Book::new();
        let start = 0x2_0000_0000usize;
        let block = start / BLOCK + 3;
        assert!(book.own(block, 1, BLOCK as u64));
        assert!(book.fetching(block));
        assert_eq!(book.fetched(block), Some(BLOCK as u64));
        let off = 3 * BLOCK;
        let (parts, cut) = book.cut(1, start, off, off + BLOCK);
        assert_eq!(parts, vec![(off, off + BLOCK)], "the declared write is compared");
        assert_eq!(cut, 0);
        assert!(!book.holds(block, 1), "its landing is not skipped");
        assert!(!book.own(block, 1, BLOCK as u64), "and the landing cannot take it again");
    }

    #[test]
    fn a_fetched_owned_piece_is_compared_and_landed_again_with_its_hashes_redone() {
        // Through the module's own book: a copy at an address no other test
        // uses. Owned: its block is cut from compares and its landing kept
        // on the card. Fetched: demoted, compared again, landed again, and
        // the copy's hashes are due again.
        let start = 0x5_1230_0000usize;
        let shadow = crate::shadow::Shadow::unbacked(start as u64, std::ptr::null_mut(), (8 * BLOCK) as u64, true);
        let block = start / BLOCK + 2;
        {
            let mut book = super::book();
            assert!(book.own(block, shadow.id(), BLOCK as u64));
            super::publish(&book);
        }
        let (lo, hi) = (2 * BLOCK, 3 * BLOCK);
        let declared = [(start, start + 4 * BLOCK)];
        assert_eq!(
            super::cut(&shadow, &declared),
            Some(vec![(start, start + lo), (start + hi, start + 4 * BLOCK)])
        );
        assert!(super::skip_landing(&shadow, lo, hi));
        assert!(!shadow.card_hash_stale());
        let piece = super::lazy_land::Piece {
            shadow: shadow.clone(),
            lo,
            hi,
            fence: 1,
            title: start + lo,
            since: 0,
            destroyed: false,
            claimed: true,
            owned: true,
        };
        super::begin(&piece, false);
        assert_eq!(super::book().state(block), Some(State::Fetching));
        super::fetched(&piece);
        assert_eq!(super::book().state(block), Some(State::Demoted));
        assert!(shadow.card_hash_stale(), "the next compare hashes the copy whole");
        assert_eq!(super::cut(&shadow, &declared), None, "the shader's write is compared");
        assert!(!super::skip_landing(&shadow, lo, hi), "and landed as any other piece");
        // Freed memory: forgotten.
        super::forget(start, 8 * BLOCK);
        assert_eq!(super::book().state(block), None);
    }

    #[test]
    fn other_views_lead_to_their_owned_block_until_it_is_fetched() {
        // Blocks no other test uses; nothing is guarded, so the release
        // changes no protection.
        let primary = 0x6_2000_0000usize / BLOCK;
        let (a, b) = (0x6_3000_0000usize / BLOCK, 0x6_4000_0000usize / BLOCK);
        super::add_aliases(primary, &[a, b]);
        assert!(super::aliases_any());
        assert_eq!(super::alias_primary(a * BLOCK + 0x123), Some(primary * BLOCK + 0x123));
        assert_eq!(super::alias_primary(b * BLOCK), Some(primary * BLOCK));
        assert_eq!(super::alias_primary(primary * BLOCK), None, "the block itself is no alias");
        assert_eq!(super::alias_ranges(a * BLOCK + 8, 16), vec![(primary * BLOCK, BLOCK)]);
        assert_eq!(super::alias_ranges(a * BLOCK - 8, 16), vec![(primary * BLOCK, BLOCK)], "a read that ends in it");
        assert!(super::alias_ranges(a * BLOCK + BLOCK, 16).is_empty());
        // The block is fetched: its aliases go, their guards at the release.
        super::drop_aliases(primary);
        assert_eq!(super::alias_primary(a * BLOCK), None);
        assert!(super::alias_ranges(b * BLOCK, BLOCK).is_empty());
        super::release_aliases();
        // Freed memory under an alias forgets it, and only it.
        super::add_aliases(primary, &[a, b]);
        {
            let mut book = super::book();
            assert!(book.own(primary, 77, BLOCK as u64));
            super::publish(&book);
        }
        super::forget(a * BLOCK, BLOCK);
        assert_eq!(super::alias_primary(a * BLOCK), None);
        assert_eq!(super::alias_primary(b * BLOCK), Some(primary * BLOCK));
        super::forget(primary * BLOCK, BLOCK);
        assert_eq!(super::alias_primary(b * BLOCK), None, "the owned block's memory went: its aliases too");
    }

    #[test]
    fn the_copys_part_of_a_block_is_taken() {
        let start = 0x3_0000_8000usize;
        let len = 4 * BLOCK;
        // Offset 0 lies in a block that begins before the copy.
        let first = (start / BLOCK + 1) * BLOCK - start;
        assert_eq!(block_part(start, len, 0), (0, first));
        assert_eq!(block_part(start, len, first - 1), (0, first));
        assert_eq!(block_part(start, len, first + 5), (first, first + BLOCK));
        // The last block runs past the copy's end.
        assert_eq!(block_part(start, len, len - 1), (first + 3 * BLOCK, len));
        // An aligned copy: every block is whole.
        assert_eq!(block_part(BLOCK * 8, len, 0), (0, BLOCK));
        assert_eq!(block_part(BLOCK * 8, len, len - 1), (len - BLOCK, len));
        // A copy smaller than a block, inside one.
        assert_eq!(block_part(BLOCK * 8 + 64, 256, 10), (0, 256));
    }
}
