//! Classes of title memory learnt from what is done to it, so that memory
//! nobody writes costs nothing a frame (`VICTORY_ADAPTIVE=1`; off unless
//! that, read once). Off, nothing here is asked and nothing changes.
//!
//! The write watch (`crate::watch`) asks the kernel, before the copies of a
//! submission are brought up to date, which pages of their ranges were
//! written: some 1.5 GB a frame of write-watched memory, nearly all of it
//! unchanged (access census, run 647). The class a range was declared with
//! does not tell how it is used, so each 64 KiB block of write-watched
//! memory gets a class from what is seen of it:
//!
//! - hot: written in the last frames. Asked about as before, the kernel
//!   naming the written 4 KiB pages; no protection is changed for it.
//! - cold: not written for [`COLD_AFTER`] frames (more after flapping, see
//!   [`threshold`]). Made read-only once, a run of neighbours in one
//!   `VirtualProtect`, and never asked about again: every asking leaves it
//!   out ([`ask`]), a copy whose range holds only such blocks is known
//!   current with no asking and no walk ([`epoch`]). The first
//!   write faults ([`fault`]): the block is given its write access back and
//!   is hot again; the write itself goes into the kernel's write watch,
//!   which names the 4 KiB pages written at the next asking (the rest of the
//!   block stays clean).
//! - immutable: as cold, for a block written at most once before it went
//!   quiet (filled at load). Told apart for the counts and the transitions.
//! - card: blocks the card's results are put into (`crate::watch::landing`)
//!   or that a held piece guards (`crate::watch::lazy_guard_why`): never made
//!   read-only by us, so ours and the card's writes change no protection.
//!
//! Hysteresis: a block that faults soon after it was made read-only waits
//! twice as long before it is made so again (up to 2^[`MOST_FLAPS`] times);
//! one that stayed quiet for [`LONG`] frames before its fault waits less.
//!
//! What does not fault: the kernel's writes (file reads), ours, the title's
//! own changes of protection, memory given back. Each has a hook that gives
//! the blocks their write access back first ([`release`], [`forget`]):
//! `crate::watch::writing`, `kernel_writing`, `title_memory_freed`,
//! `title_memory_unmapping`, `title_memory_remapped`, `title_memory_allocated`
//! and `title_memory_protecting` (the title's `VirtualProtect`).
//!
//! The refresh before a submission: a copy proved current keeps a stamp of
//! the change counters of its blocks ([`epoch`], moved by every note of the
//! journal, change of the guards' bits and block made read-only or opened
//! there). While the sum is the same and the blocks the bits do not know lie
//! in the asking that stands, the copy is current with no walk of its pages
//! (`Shadow::stamp_quiet`): only copies over dirty pages are walked.
//!
//! View memory (sections shown at several addresses) cannot be write-watched;
//! its guards (`crate::watch`) keep each clean block known by a bit with no
//! asking, every view of a page guarded together, so a write through any
//! view faults and tells every view as written. Here its blocks are classed
//! by their write faults ([`view_faulted`]): one written again and again
//! within a frame is not guarded again by each asking that finds it written
//! but once at the end of the submission, neighbours in one call
//! ([`defer`], `crate::watch::rearm_deferred`). Write-watched memory has a
//! single address per page.

use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicPtr, AtomicU32, AtomicU64, Ordering};

/// Whether the per-part clocks run (`VICTORY_ADAPTIVE_TIMING=1`, or a
/// diagnostics build; read once): the counters cost an atomic each, the
/// clocks a read of the timer, so they are off in a plain release run.
pub(crate) fn timing() -> bool {
    #[cfg(test)]
    if ON_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") || std::env::var_os("VICTORY_ADAPTIVE_TIMING").is_some_and(|v| v == "1"))
}

/// A clock reading for [`timed`], when the clocks run.
pub(crate) fn clock() -> Option<std::time::Instant> {
    timing().then(std::time::Instant::now)
}

/// The unit classed: the console's page, the guards' block.
pub(crate) const BLOCK: usize = 64 << 10;

/// Frames without a write before a hot block is made read-only.
pub(crate) const COLD_AFTER: u64 = 8;
/// Most doublings of [`COLD_AFTER`] for a block that flaps.
pub(crate) const MOST_FLAPS: u32 = 6;
/// Frames read-only after which a fault counts as a change of behaviour,
/// not a flap.
pub(crate) const LONG: u64 = 256;

/// `VICTORY_ADAPTIVE=1` (off unless exactly that, read once).
///
/// What it does: write-watched blocks the title has not written for some
/// frames are made read-only and left out of every asking of the write
/// watch; a copy with no change at its blocks since it was last proved
/// current is known current by their counters ([`epoch`]) with no walk; view
/// blocks written again and again are guarded once a submission. Measured before (run 647,
/// access census): 1.2 GB a frame of read-write GPU memory and 0.25 GB of
/// undeclared memory asked about for 12 MB uploaded.
///
/// How a picture could break: a write that changes a read-only block with
/// no fault and no hook (a kernel write not told through `kernel_writing`
/// or `writing`) would fail with an access error rather than go unseen; a
/// block left read-only after its memory went and came back with no hook
/// would be taken for unwritten (the hooks are `title_memory_freed`,
/// `title_memory_allocated`, `title_memory_unmapping`/`_remapped`).
/// Off, nothing here runs: no block is classed or made read-only.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if ON_IN_TEST.get() {
        return true;
    }
    level() >= 1
}

/// `VICTORY_ADAPTIVE`'s level: 0 off, 1 (`=1`) on. Read once. (Levels 2, 3
/// and 4, which opened view blocks ahead, widened proofs and kept view blocks
/// open, measured no gain or a regression and were removed.)
pub(crate) fn level() -> u8 {
    #[cfg(test)]
    if ON_IN_TEST.get() {
        return 1;
    }
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("VICTORY_ADAPTIVE").as_deref() {
        Ok("1") => 1,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! {
    static ON_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FRAME_IN_TEST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Turns the switch on for this thread's calls (other modules' tests).
#[cfg(test)]
pub(crate) fn on_in_test() {
    ON_IN_TEST.set(true);
}

/// Copy decisions answered by the stamp so far (other modules' tests).
#[cfg(test)]
pub(crate) fn quiet_hits() -> u64 {
    COUNT[C::Quiet as usize].load(Ordering::Relaxed)
}

/// View blocks whose guard was left for the end of a submission so far.
#[cfg(test)]
pub(crate) fn deferred_count() -> u64 {
    COUNT[C::Deferred as usize].load(Ordering::Relaxed)
}

fn now() -> u64 {
    #[cfg(test)]
    if let Some(frame) = FRAME_IN_TEST.get() {
        return frame;
    }
    crate::frame::current()
}

/// The class of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Unseen = 0,
    Hot = 1,
    Cold = 2,
    Immutable = 3,
    Card = 4,
}

const CLASSES: usize = 5;

impl Class {
    fn of(state: u32) -> Class {
        match state & CLASS_MASK {
            1 => Class::Hot,
            2 => Class::Cold,
            3 => Class::Immutable,
            4 => Class::Card,
            _ => Class::Unseen,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Class::Unseen => "unseen",
            Class::Hot => "hot",
            Class::Cold => "cold",
            Class::Immutable => "immutable",
            Class::Card => "card",
        }
    }
}

// A block's state, one word: class, whether the protection is ours (set
// before it is made read-only, cleared once its write access is back),
// flaps, frames written, card writes, the modifiers of its protection, and
// a frame (the last write while open; when it was made read-only while so).
const CLASS_MASK: u32 = 0x7;
const MINE: u32 = 1 << 3;
const FLAPS_SHIFT: u32 = 4;
const FLAPS_MASK: u32 = 0xf << FLAPS_SHIFT;
const WRITES_SHIFT: u32 = 8;
const WRITES_MASK: u32 = 0xf << WRITES_SHIFT;
const CARD_SHIFT: u32 = 12;
const CARD_MASK: u32 = 0x3 << CARD_SHIFT;
const NOCACHE: u32 = 1 << 14;
const WRITE_COMBINE: u32 = 1 << 15;
const FRAME_SHIFT: u32 = 16;

fn field(state: u32, mask: u32, shift: u32) -> u32 {
    (state & mask) >> shift
}

fn with(state: u32, mask: u32, shift: u32, value: u32) -> u32 {
    (state & !mask) | ((value << shift) & mask)
}

fn frame_of(state: u32) -> u16 {
    (state >> FRAME_SHIFT) as u16
}

fn with_frame(state: u32, frame: u64) -> u32 {
    (state & 0xffff) | (u32::from(frame as u16) << FRAME_SHIFT)
}

/// Frames from `state`'s frame to `frame` (modulo 2^16: a block left for
/// longer may look younger, which only delays it).
fn since(state: u32, frame: u64) -> u64 {
    u64::from((frame as u16).wrapping_sub(frame_of(state)))
}

/// Frames without a write before a block with `state` is made read-only.
fn threshold(state: u32) -> u64 {
    let flaps = field(state, FLAPS_MASK, FLAPS_SHIFT).min(MOST_FLAPS);
    let base = COLD_AFTER << flaps;
    // Blocks the card's results go into wait longer still.
    if Class::of(state) == Class::Card { base << 2 } else { base }
}

/// The protection a block of `state` has when open.
fn open_protection(state: u32) -> u32 {
    use windows_sys::Win32::System::Memory::{PAGE_NOCACHE, PAGE_READWRITE, PAGE_WRITECOMBINE};
    PAGE_READWRITE
        | if state & NOCACHE != 0 { PAGE_NOCACHE } else { 0 }
        | if state & WRITE_COMBINE != 0 { PAGE_WRITECOMBINE } else { 0 }
}

/// Blocks of one 4 GiB piece of the address space.
const PIECE: usize = 1 << 16;
/// Pieces of 128 TiB.
const PIECES: usize = 1 << 15;

struct Piece {
    state: Box<[AtomicU32]>,
    /// A bit per block read-only by our hand right now.
    armed: Box<[AtomicU64]>,
}

static TABLE: [AtomicPtr<Piece>; PIECES] = [const { AtomicPtr::new(std::ptr::null_mut()) }; PIECES];

/// The piece of `block`, if made. Never frees: safe in the fault handler.
fn piece(block: usize) -> Option<&'static Piece> {
    // SAFETY: null, or a piece made by `made`, never freed.
    TABLE.get(block / PIECE).and_then(|p| unsafe { p.load(Ordering::Acquire).as_ref() })
}

fn made(block: usize) -> Option<&'static Piece> {
    let place = TABLE.get(block / PIECE)?;
    if place.load(Ordering::Acquire).is_null() {
        let new = Box::into_raw(Box::new(Piece {
            state: (0..PIECE).map(|_| AtomicU32::new(0)).collect(),
            armed: (0..PIECE / 64).map(|_| AtomicU64::new(0)).collect(),
        }));
        if place.compare_exchange(std::ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire).is_err() {
            // SAFETY: made just now, and another thread's is there.
            drop(unsafe { Box::from_raw(new) });
        }
    }
    piece(block)
}

#[cfg(test)]
fn state(block: usize) -> u32 {
    piece(block).map_or(0, |p| p.state[block % PIECE].load(Ordering::Acquire))
}

/// The class of `block`.
#[cfg(test)]
fn class(block: usize) -> Class {
    Class::of(state(block))
}

/// Whether `block` is read-only by our hand.
#[cfg(test)]
fn armed(block: usize) -> bool {
    piece(block).is_some_and(|p| p.armed[block % PIECE / 64].load(Ordering::Acquire) >> (block % 64) & 1 != 0)
}

/// Takes `block`'s armed bit: whether this call cleared it.
fn take_armed(p: &Piece, block: usize) -> bool {
    let bit = 1u64 << (block % 64);
    p.armed[block % PIECE / 64].fetch_and(!bit, Ordering::AcqRel) & bit != 0
}

/// The armed bits of `[first, last)` from word `word` (of 64 blocks), as a
/// mask of the word.
pub(crate) fn armed_word(word: usize, first: usize, last: usize) -> u64 {
    let block = word * 64;
    let Some(p) = piece(block) else { return 0 };
    let bits = p.armed[block % PIECE / 64].load(Ordering::Acquire);
    let lo = first.max(block) - block;
    let hi = last.min(block + 64) - block;
    if lo >= hi {
        return 0;
    }
    let mask = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
    bits & mask
}

/// Whether any block of `[first, last)` is read-only by our hand.
pub(crate) fn any_armed(first: usize, last: usize) -> bool {
    ARMED_NOW.load(Ordering::Relaxed) > 0 && (first / 64..last.div_ceil(64)).any(|w| armed_word(w, first, last) != 0)
}

/// Whether every block of `[first, last)` is read-only by our hand: nothing
/// was written there since a copy that holds them last took them, or the
/// write faulted and [`epoch`] moved.
pub(crate) fn quiet_blocks(first: usize, last: usize) -> bool {
    if first >= last || ARMED_NOW.load(Ordering::Relaxed) == 0 {
        return false;
    }
    (first / 64..last.div_ceil(64)).all(|w| {
        let lo = first.max(w * 64) - w * 64;
        let hi = last.min(w * 64 + 64) - w * 64;
        let mask = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
        armed_word(w, first, last) == mask
    })
}

/// The runs of `[first, last)` that are not read-only by our hand, in order.
pub(crate) fn hot_runs(first: usize, last: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |a: usize, b: usize| match runs.last_mut() {
        Some(r) if r.1 == a => r.1 = b,
        _ => runs.push((a, b)),
    };
    for w in first / 64..last.div_ceil(64) {
        let lo = first.max(w * 64);
        let hi = last.min(w * 64 + 64);
        let armed = armed_word(w, first, last);
        if armed == 0 {
            push(lo, hi);
            continue;
        }
        for block in lo..hi {
            if armed >> (block - w * 64) & 1 == 0 {
                push(block, block + 1);
            }
        }
    }
    runs
}

/// The change counter of the blocks that hold `[start, end)`
/// (`crate::watch::quiet_epoch`): moved by every note of the journal there,
/// every change of the guards' bits there, and every block of ours made
/// read-only or opened there ([`touched`]). A copy that proved itself
/// current with this read before the proof stays current while it is the
/// same and the blocks it holds that are not known by their bits lie in the
/// submission's asking (`Shadow::stamp_quiet`): a change elsewhere does not
/// end it.
#[cfg(test)]
pub(crate) fn epoch(start: usize, end: usize) -> u64 {
    crate::watch::quiet_epoch(start, end)
}

/// A change of `block` ([`epoch`]). No allocation: safe in the handler.
fn touched(block: usize) {
    crate::watch::touched(block);
}

/// Blocks read-only by our hand now.
static ARMED_NOW: AtomicI64 = AtomicI64::new(0);
/// Blocks per class now.
static IN_CLASS: [AtomicI64; CLASSES] = [const { AtomicI64::new(0) }; CLASSES];

/// Counters since the last line ([`presented`]).
#[derive(Clone, Copy)]
enum C {
    /// Bytes the kernel was asked about through [`ask`].
    Asked,
    /// Bytes of askings left out because they were read-only.
    Skipped,
    /// `VirtualProtect` calls making blocks read-only, their ns, the blocks.
    ArmCalls,
    ArmNs,
    Armed,
    /// Blocks found written between the asking and their guard.
    ArmedWritten,
    /// Write faults on read-only blocks, their ns.
    Faults,
    FaultNs,
    /// `VirtualProtect` calls giving write access back outside faults, ns,
    /// blocks.
    OpenCalls,
    OpenNs,
    Opened,
    /// Blocks forgotten (memory given back).
    Forgotten,
    /// Copy decisions answered by [`epoch`] alone, and their bytes.
    Quiet,
    QuietBytes,
    /// Bytes of copies' ranges the refreshes walked (proved current or
    /// copied from), the census's "checked".
    Checked,
    /// 4 KiB pages the kernel named written in hot blocks.
    DirtyPages,
    /// Transitions: hot to cold, hot to immutable, cold to hot, immutable to
    /// hot, to card.
    HotCold,
    HotImmutable,
    ColdHot,
    ImmutableHot,
    ToCard,
    /// View blocks: write faults seen, guards left for the end of the
    /// submission, and at its end the runs and blocks guarded.
    ViewFaults,
    Deferred,
    RearmRuns,
    Rearmed,
}

const COUNTERS: usize = C::Rearmed as usize + 1;

static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

fn add(c: C, n: u64) {
    COUNT[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// A copy decision of `bytes` was answered by [`epoch`] alone.
pub(crate) fn quiet_hit(bytes: usize) {
    if on() {
        add(C::Quiet, 1);
        add(C::QuietBytes, bytes as u64);
    }
}

/// A refresh walked `bytes` of a copy's range (the census's "checked").
pub(crate) fn checked(bytes: usize) {
    if on() {
        add(C::Checked, bytes as u64);
    }
}

/// Sets `block`'s state with `f`, keeping the class counts; the state before.
fn update(p: &Piece, block: usize, f: impl Fn(u32) -> u32) -> u32 {
    let cell = &p.state[block % PIECE];
    let before = cell.fetch_update(Ordering::AcqRel, Ordering::Acquire, |s| Some(f(s))).unwrap_or_else(|s| s);
    let after = f(before);
    let (a, b) = (Class::of(before), Class::of(after));
    if a != b {
        IN_CLASS[a as usize].fetch_sub(1, Ordering::Relaxed);
        IN_CLASS[b as usize].fetch_add(1, Ordering::Relaxed);
        match (a, b) {
            (Class::Hot | Class::Unseen | Class::Card, Class::Cold) => add(C::HotCold, 1),
            (Class::Hot | Class::Unseen | Class::Card, Class::Immutable) => add(C::HotImmutable, 1),
            (Class::Cold, Class::Hot) => add(C::ColdHot, 1),
            (Class::Immutable, Class::Hot) => add(C::ImmutableHot, 1),
            (_, Class::Card) => add(C::ToCard, 1),
            _ => {}
        }
    }
    before
}

/// What gave a read-only block its write access back.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Who {
    /// A write fault of the title's (or ours, through a plain store).
    Fault,
    /// A write the kernel or we are about to make.
    Kernel,
    /// The card's results are about to go in, or a held piece guards it.
    Card,
    /// The title changes the protection itself.
    Title,
}

/// The state after an open by `who` at `frame`.
fn opened_state(s: u32, who: Who, frame: u64) -> u32 {
    let was = Class::of(s);
    let mut flaps = field(s, FLAPS_MASK, FLAPS_SHIFT);
    if matches!(was, Class::Cold | Class::Immutable) {
        // Read-only long: what it does has changed, not a flap.
        flaps = if since(s, frame) >= LONG { flaps.saturating_sub(1) } else { (flaps + 1).min(MOST_FLAPS) };
    }
    let writes = (field(s, WRITES_MASK, WRITES_SHIFT) + 1).min(15);
    let mut s = with(s, FLAPS_MASK, FLAPS_SHIFT, flaps);
    s = with(s, WRITES_MASK, WRITES_SHIFT, writes);
    s = if who == Who::Card {
        let card = (field(s, CARD_MASK, CARD_SHIFT) + 1).min(3);
        with(with(s, CARD_MASK, CARD_SHIFT, card), CLASS_MASK, 0, Class::Card as u32)
    } else if was == Class::Card {
        s
    } else {
        with(s, CLASS_MASK, 0, Class::Hot as u32)
    };
    with_frame(s, frame)
}

/// Gives `block` (of piece `p`, its armed bit taken by the caller) its write
/// access back.
fn open_block(p: &Piece, block: usize, who: Who) -> bool {
    let s = p.state[block % PIECE].load(Ordering::Acquire);
    let mut old = 0;
    // SAFETY: a block we made read-only; only its protection changes.
    let done = unsafe {
        crate::watch::vprotect((block * BLOCK) as *const _, BLOCK, open_protection(s), &mut old, crate::watch::Why::AdaptOpen)
    } != 0;
    let frame = now();
    update(p, block, |s| opened_state(s, who, frame) & !MINE);
    ARMED_NOW.fetch_sub(1, Ordering::Relaxed);
    touched(block);
    done
}

/// For the vectored handler: a write fault at `at`. Whether it was a block
/// read-only by our hand (its write access is back, or another thread is
/// giving it back: the write is to be made again). No lock, no allocation.
pub(crate) fn fault(at: usize) -> bool {
    let block = at / BLOCK;
    let Some(p) = piece(block) else { return false };
    let cell = &p.state[block % PIECE];
    if cell.load(Ordering::Acquire) & MINE == 0 {
        return false;
    }
    let began = clock();
    let waiting = std::cell::OnceCell::new();
    loop {
        if take_armed(p, block) {
            open_block(p, block, Who::Fault);
            add(C::Faults, 1);
            if let Some(began) = began {
                add(C::FaultNs, began.elapsed().as_nanos() as u64);
            }
            // (As the held pieces' faults are: the census's "cpu faults".)
            crate::access::census::fault(at, true);
            return true;
        }
        // Being made read-only (the bit comes after the protection) or
        // opened by another thread: the write is made again after.
        if cell.load(Ordering::Acquire) & MINE == 0 || waiting.get_or_init(std::time::Instant::now).elapsed() > std::time::Duration::from_millis(2) {
            return true;
        }
        std::hint::spin_loop();
    }
}

/// Held while blocks are made read-only or opened outside a fault, so that
/// a release never meets a block half made read-only.
static ARMING: Mutex<()> = Mutex::new(());

fn arming() -> Timed<'static, ()> {
    lock(Lock::Arming, &ARMING)
}

/// Gives the read-only blocks of `[at, at + len)` their write access back
/// before a write that does not fault, or a change of the memory, by `who`.
/// With [`Who::Card`] every block of the range is classed card too. Returns
/// the blocks opened.
pub(crate) fn release(at: usize, len: usize, who: Who) -> usize {
    if len == 0 {
        return 0;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if who == Who::Card && on() {
        let frame = now();
        for block in first..last {
            if let Some(p) = made(block) {
                let st = p.state[block % PIECE].load(Ordering::Acquire);
                if Class::of(st) == Class::Card && field(st, CARD_MASK, CARD_SHIFT) == 3 && since(st, frame) == 0 {
                    continue;
                }
                update(p, block, |s| {
                    if s & MINE != 0 {
                        s
                    } else {
                        let card = (field(s, CARD_MASK, CARD_SHIFT) + 1).min(3);
                        with_frame(with(with(s, CARD_MASK, CARD_SHIFT, card), CLASS_MASK, 0, Class::Card as u32), frame)
                    }
                });
            }
        }
    }
    if !any_armed(first, last) {
        return 0;
    }
    let _held = arming();
    let began = clock();
    let mut taken = Vec::new();
    for w in first / 64..last.div_ceil(64) {
        let mut bits = armed_word(w, first, last);
        while bits != 0 {
            let block = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if let Some(p) = piece(block)
                && take_armed(p, block)
            {
                taken.push(block);
            }
        }
    }
    let calls = open_blocks(&taken, who);
    add(C::OpenCalls, calls as u64);
    add(C::Opened, taken.len() as u64);
    if let Some(began) = began {
        add(C::OpenNs, began.elapsed().as_nanos() as u64);
    }
    taken.len()
}

/// Gives the blocks `taken` (ascending, their armed bits taken by the caller)
/// their write access back, a run of neighbours with one protection in one
/// `VirtualProtect`. Returns the calls made.
fn open_blocks(taken: &[usize], who: Who) -> usize {
    let mut calls = 0;
    let mut at = 0;
    while at < taken.len() {
        let prot_of = |block: usize| piece(block).map_or(0, |p| open_protection(p.state[block % PIECE].load(Ordering::Acquire)));
        let prot = prot_of(taken[at]);
        let mut end = at + 1;
        while end < taken.len() && taken[end] == taken[end - 1] + 1 && prot_of(taken[end]) == prot {
            end += 1;
        }
        let mut old = 0;
        // SAFETY: blocks we made read-only; only their protection changes.
        unsafe {
            crate::watch::vprotect((taken[at] * BLOCK) as *const _, (end - at) * BLOCK, prot, &mut old, crate::watch::Why::AdaptOpen)
        };
        calls += 1;
        let frame = now();
        for &block in &taken[at..end] {
            if let Some(p) = piece(block) {
                update(p, block, |s| opened_state(s, who, frame) & !MINE);
            }
            ARMED_NOW.fetch_sub(1, Ordering::Relaxed);
            touched(block);
        }
        at = end;
    }
    calls
}

/// The memory `[at, at + len)` is given back, changes or is given anew
/// (with no length: the whole allocation at `at`): what was learnt of its
/// blocks goes, and a block still read-only by our hand gets its write
/// access back. (Memory given anew where read-only blocks were, after a free
/// that raced with their guard, is the title's own: its protection is left
/// as it is, only the notes go.)
pub(crate) fn forget(at: usize, len: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
    if TABLE_USED.load(Ordering::Relaxed) == 0 {
        return;
    }
    let len = if len == 0 { allocation_len(at) } else { len };
    if len == 0 {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    // Nothing noted there (most calls): no lock.
    let mut any = false;
    let mut block = first;
    while block < last && !any {
        match piece(block) {
            None => block = (block / PIECE + 1) * PIECE,
            Some(p) => {
                any = p.state[block % PIECE].load(Ordering::Acquire) != 0;
                block += 1;
            }
        }
    }
    if !any {
        return;
    }
    let _held = arming();
    let mut n = 0;
    for block in first..last {
        let Some(p) = piece(block) else { continue };
        if take_armed(p, block) {
            ARMED_NOW.fetch_sub(1, Ordering::Relaxed);
            let s = p.state[block % PIECE].load(Ordering::Acquire);
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let known = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) } != 0;
            if known && info.Protect & 0xff == PAGE_READONLY {
                let mut old = 0;
                // SAFETY: a block we made read-only.
                unsafe {
                    crate::watch::vprotect((block * BLOCK) as *const _, BLOCK, open_protection(s), &mut old, crate::watch::Why::AdaptOpen)
                };
                add(C::OpenCalls, 1);
            }
            touched(block);
        }
        if p.state[block % PIECE].load(Ordering::Acquire) != 0 {
            update(p, block, |_| 0);
            n += 1;
        }
    }
    add(C::Forgotten, n);
    drop(_held);
    let mut deferred = lock(Lock::Deferred, &DEFERRED);
    deferred.retain(|&b| b < first || b >= last);
}

/// View memory (sections, guarded by `crate::watch`). Its blocks are classed
/// by their write faults alone: the word's write count is the faults of the
/// frame of its frame, its flap count those of the frame before.
///
/// A view block the title writes several times within a frame faulted, was
/// guarded again by the next asking and faulted again: a protection change
/// on each side every time. Such a block is not guarded by the asking that
/// finds it written ([`defer`]): it is told written by every asking of the
/// submission (it is open, its writes are not seen one by one) and guarded
/// once at its end, a run of neighbours per call
/// (`crate::watch::rearm_deferred`), left not clean so that the next asking
/// tells it written once more.
pub(crate) fn view_faulted(block: usize, began: Option<std::time::Instant>) {
    if !on() {
        return;
    }
    timed(Part::ViewFault, began);
    TABLE_USED.store(1, Ordering::Relaxed);
    add(C::ViewFaults, 1);
    let frame = now();
    let Some(p) = made(block) else { return };
    update(p, block, |s| view_write(s, frame));
}

/// `s` written (faulted or told written while open) at `frame`.
fn view_write(s: u32, frame: u64) -> u32 {
    let writes = field(s, WRITES_MASK, WRITES_SHIFT);
    let gap = since(s, frame);
    let unseen = Class::of(s) == Class::Unseen;
    let s = match gap {
        _ if unseen => with(with(s, FLAPS_MASK, FLAPS_SHIFT, 0), WRITES_MASK, WRITES_SHIFT, 1),
        0 => with(s, WRITES_MASK, WRITES_SHIFT, (writes + 1).min(15)),
        1 => with(with(s, FLAPS_MASK, FLAPS_SHIFT, writes), WRITES_MASK, WRITES_SHIFT, 1),
        _ => with(with(s, FLAPS_MASK, FLAPS_SHIFT, 0), WRITES_MASK, WRITES_SHIFT, 1),
    };
    with_frame(with(s, CLASS_MASK, 0, Class::Hot as u32), frame)
}

/// Whether view block `block` is written several times a frame, this frame
/// or the one before.
pub(crate) fn view_hot(block: usize) -> bool {
    let Some(p) = piece(block) else { return false };
    let s = p.state[block % PIECE].load(Ordering::Acquire);
    if Class::of(s) != Class::Hot {
        return false;
    }
    match since(s, now()) {
        0 => field(s, WRITES_MASK, WRITES_SHIFT) >= 2 || field(s, FLAPS_MASK, FLAPS_SHIFT) >= 2,
        1 => field(s, WRITES_MASK, WRITES_SHIFT) >= 2,
        _ => false,
    }
}

/// View blocks to guard at the end of the submission.
static DEFERRED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// `block` (a view block found written) is guarded at the end of the
/// submission, not now.
pub(crate) fn defer(block: usize) {
    add(C::Deferred, 1);
    if let Some(p) = piece(block) {
        let frame = now();
        update(p, block, |s| view_write(s, frame));
    }
    lock(Lock::Deferred, &DEFERRED).push(block);
}

/// The blocks [`defer`]red so far, taken.
pub(crate) fn take_deferred() -> Vec<usize> {
    std::mem::take(&mut *lock(Lock::Deferred, &DEFERRED))
}

/// The end-of-submission pass guarded `blocks` blocks in `runs` calls.
pub(crate) fn rearmed(runs: usize, blocks: usize) {
    add(C::RearmRuns, runs as u64);
    add(C::Rearmed, blocks as u64);
}

/// Whether anything was ever classed (a cheap way out of [`forget`]).
static TABLE_USED: AtomicU64 = AtomicU64::new(0);

/// The bytes of the allocation at `at`, from `at` on (0: none).
fn allocation_len(at: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let query = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0).then_some(info)
    };
    let Some(first) = query(at) else { return 0 };
    if first.State == MEM_FREE {
        return 0;
    }
    let base = first.AllocationBase as usize;
    let mut end = at;
    while let Some(info) = query(end) {
        if info.State == MEM_FREE || info.AllocationBase as usize != base || info.RegionSize == 0 {
            break;
        }
        end = info.BaseAddress as usize + info.RegionSize;
    }
    end - at
}

/// The kernel's answer for one range of blocks: the pages written, with the
/// 4 KiB parts of each, in order; `None` if not write-watched memory of one
/// reservation.
pub(crate) type Raw = fn(usize, usize) -> Option<Vec<(usize, u16)>>;

/// The kernel asked about blocks `[first, last)` by `raw`, leaving out those
/// read-only by our hand (nothing was written there since: it would have
/// faulted). Blocks found quiet long enough are made read-only after; what
/// was written to them between the asking and the guard is in the answer.
/// The caller holds the range (`crate::watch`'s `Asking`).
pub(crate) fn ask(first: usize, last: usize, raw: Raw) -> Option<Vec<(usize, u16)>> {
    let began = clock();
    let answer = ask_timed(first, last, raw);
    timed(Part::KernelAsk, began);
    answer
}

fn ask_timed(first: usize, last: usize, raw: Raw) -> Option<Vec<(usize, u16)>> {
    let runs = if any_armed(first, last) { hot_runs(first, last) } else { vec![(first, last)] };
    let mut pages = Vec::new();
    let asked: usize = runs.iter().map(|&(a, b)| b - a).sum();
    // The calls: the hot runs, or with `VICTORY_ASK_MERGE` those apart by a
    // few read-only blocks together.
    let calls = merge_runs(&runs, merge_gap());
    if calls.len() >= PARALLEL_MIN && parallel() && PARALLEL_OK.get() {
        pages = asked_together(calls, raw)?;
    } else {
        for (a, b) in calls {
            match raw(a, b) {
                Some(found) => pages.extend(found),
                None => {
                    // The calls before this one reset what they found: kept
                    // for the caller ([`take_orphans`]), or those writes were
                    // lost to every later asking.
                    if !pages.is_empty() {
                        ORPHANS.with(|o| o.borrow_mut().append(&mut pages));
                    }
                    return None;
                }
            }
        }
    }
    add(C::Asked, (asked * BLOCK) as u64);
    let skipped = last - first - asked;
    if skipped != 0 {
        add(C::Skipped, (skipped * BLOCK) as u64);
        for (a, b) in quiet_runs(first, last, &runs) {
            crate::access::census::count(crate::access::census::Looked::Quiet, a * BLOCK, (b - a) * BLOCK, 0);
        }
    }
    add(C::DirtyPages, pages.iter().map(|p| u64::from(p.1.count_ones())).sum());
    let late = settle(&runs, &pages, raw);
    if late.is_empty() {
        return Some(pages);
    }
    pages.extend(late);
    pages.sort_unstable_by_key(|p| p.0);
    let mut merged: Vec<(usize, u16)> = Vec::with_capacity(pages.len());
    for (page, parts) in pages {
        match merged.last_mut() {
            Some(last) if last.0 == page => last.1 |= parts,
            _ => merged.push((page, parts)),
        }
    }
    Some(merged)
}

thread_local! {
    /// Pages found written (and so reset by the kernel) by the calls of an
    /// asking a later call of which failed ([`ask`] answers `None`).
    static ORPHANS: std::cell::RefCell<Vec<(usize, u16)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The pages [`ask`] found written on this thread before it answered `None`
/// (an asking over hot runs of which a later one failed: a range across two
/// reservations). The kernel has cleared their bits: the caller notes them
/// written, or no asking would ever name those writes.
pub(crate) fn take_orphans() -> Vec<(usize, u16)> {
    ORPHANS.with(|o| std::mem::take(&mut *o.borrow_mut()))
}

/// The most read-only blocks between two hot runs that one asking of the
/// kernel goes across (`VICTORY_ASK_MERGE=<blocks>`; 0, no merging, unless
/// set; read once).
///
/// A call that resets written pages costs 30-70 microseconds
/// ([`crate::watch`]'s `AHEAD_GAP`), and the submitting thread made some 340
/// of them a frame (21 ms, "kernel askings" of the adaptive line), one for
/// each hot run, the read-only blocks among the hot ones splitting a range
/// the kernel would answer whole. With the switch the runs a gap of at most
/// that many blocks apart are asked in one call that crosses the gap.
///
/// Why nothing is missed: the call covers more, never less, than the hot
/// runs, and what it finds in a read-only block (nothing, but for a write
/// nobody told of) goes in the journal as written like any other page: a
/// copy is made of it, never kept from it. The blocks' classes are brought
/// up to date from the hot runs as before ([`settle`]). The range of the
/// call lies inside the range the caller asked, which is one write-watched
/// reservation as it was without adaptive classes. What can cost: the
/// kernel walks the gap's pages too, if its time is by the pages and not by
/// the call.
fn merge_gap() -> usize {
    #[cfg(test)]
    if MERGE_IN_TEST.get() != 0 {
        return MERGE_IN_TEST.get();
    }
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("VICTORY_ASK_MERGE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

#[cfg(test)]
thread_local! {
    static MERGE_IN_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `runs` (in order, apart) with those at most `gap` blocks apart joined.
fn merge_runs(runs: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for &(a, b) in runs {
        match out.last_mut() {
            Some(last) if gap > 0 && a - last.1 <= gap => last.1 = b,
            _ => out.push((a, b)),
        }
    }
    out
}

/// Calls of one asking at which they are spread over the kept threads.
const PARALLEL_MIN: usize = 4;

thread_local! {
    /// Set by a flush's asking ahead on the submitting thread
    /// ([`parallel_scope`]): the only place the calls of an asking are
    /// spread (a helper thread asking for an update must not wait for helpers).
    static PARALLEL_OK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the calls of a flush's asking go to the kept threads
/// (`VICTORY_ASK_PARALLEL=1`; off unless exactly `1`, read once).
///
/// Some 516 calls a frame that reset written pages on ranges of a MiB or
/// less took 8 to 15 ms of the submitting thread (15-28 microseconds each,
/// run 799): a clean range costs 6.6 ns a page, so the price is the call
/// (page-table and TLB work), not the size. With the switch the calls of one
/// asking over a range, which are apart and ask about blocks of their own,
/// are made by the kept threads and the submitting one together, and the
/// answers joined in order, before anything is noted: what is noted, in what
/// order, and what is asked are what they were. Whether the kernel lets
/// calls reset in parallel faster than one after another is not known;
/// it is the measurement to make.
fn parallel() -> bool {
    crate::asked_for!("VICTORY_ASK_PARALLEL")
}

/// Runs `f` with [`parallel`] askings allowed on this thread.
pub(crate) fn parallel_scope<T>(f: impl FnOnce() -> T) -> T {
    let before = PARALLEL_OK.replace(parallel());
    let out = f();
    PARALLEL_OK.set(before);
    out
}

/// `raw` of each of `calls`, on the kept threads and this one; the answers
/// in the order of the calls. `None` if one is.
fn asked_together(calls: Vec<(usize, usize)>, raw: Raw) -> Option<Vec<(usize, u16)>> {
    let answers: std::sync::Arc<Vec<Mutex<Option<Option<Vec<(usize, u16)>>>>>> =
        std::sync::Arc::new((0..calls.len()).map(|_| Mutex::new(None)).collect());
    let told = answers.clone();
    let n = calls.len();
    crate::shadow::wide_each(n, move |i| {
        let (a, b) = calls[i];
        *told[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(raw(a, b));
    });
    let mut pages = Vec::new();
    for answer in answers.iter() {
        pages.extend(answer.lock().unwrap_or_else(|e| e.into_inner()).take().flatten()?);
    }
    Some(pages)
}

/// The runs of `[first, last)` between `hot` runs.
fn quiet_runs(first: usize, last: usize, hot: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = first;
    for &(a, b) in hot {
        if a > at {
            out.push((at, a));
        }
        at = b;
    }
    if at < last {
        out.push((at, last));
    }
    out
}

/// After an asking of `runs` found `pages` written: the blocks' classes are
/// brought up to date, and those quiet long enough made read-only. Returns
/// what was written to those between the asking and their guard.
fn settle(runs: &[(usize, usize)], pages: &[(usize, u16)], raw: Raw) -> Vec<(usize, u16)> {
    let frame = now();
    TABLE_USED.store(1, Ordering::Relaxed);
    let mut written = pages.iter().map(|p| p.0).peekable();
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for &(a, b) in runs {
        for block in a..b {
            while written.next_if(|&p| p < block).is_some() {}
            let was_written = written.next_if_eq(&block).is_some();
            let Some(p) = made(block) else { continue };
            let s = p.state[block % PIECE].load(Ordering::Acquire);
            if s & MINE != 0 {
                continue;
            }
            if was_written {
                // Counted once a frame.
                if Class::of(s) == Class::Unseen || since(s, frame) != 0 {
                    update(p, block, |s| {
                        let writes = (field(s, WRITES_MASK, WRITES_SHIFT) + 1).min(15);
                        let s = with(s, WRITES_MASK, WRITES_SHIFT, writes);
                        let s = if Class::of(s) == Class::Card { s } else { with(s, CLASS_MASK, 0, Class::Hot as u32) };
                        with_frame(s, frame)
                    });
                }
                continue;
            }
            if Class::of(s) == Class::Unseen {
                update(p, block, |s| with_frame(with(s, CLASS_MASK, 0, Class::Hot as u32), frame));
                continue;
            }
            if since(s, frame) < threshold(s) {
                continue;
            }
            match candidates.last_mut() {
                Some(c) if c.1 == block => c.1 = block + 1,
                _ => candidates.push((block, block + 1)),
            }
        }
    }
    let mut late = Vec::new();
    for (a, b) in candidates {
        late.extend(arm(a, b, raw));
    }
    late
}

/// Frames a block found unfit to be made read-only ([`arm`]: not committed
/// private read-write memory) is not asked about again. Such blocks (the
/// lazily committed title memory still reserved, views, other protections)
/// stayed candidates and had Windows asked about them at every asking: some
/// 2.5 ms a frame of the submitting thread in `VirtualQuery` (run 832). A
/// block that becomes fit in the meantime is only made read-only later.
const UNFIT_FRAMES: u64 = 64;

/// Blocks found unfit, by block: the frame they were.
static UNFIT: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);

fn unfit_lately(block: usize, frame: u64) -> bool {
    let unfit = UNFIT.lock().unwrap_or_else(|e| e.into_inner());
    unfit.as_ref().and_then(|u| u.get(&block)).is_some_and(|&at| frame.saturating_sub(at) < UNFIT_FRAMES)
}

fn note_unfit(first: usize, end: usize, frame: u64) {
    let mut guard = UNFIT.lock().unwrap_or_else(|e| e.into_inner());
    let unfit = guard.get_or_insert_with(std::collections::HashMap::new);
    if unfit.len() > 1 << 20 {
        unfit.clear();
    }
    for b in first..end.min(first + 4096) {
        unfit.insert(b, frame);
    }
}

/// Makes blocks `[first, last)` read-only where they can be: committed
/// private read-write memory, no held piece or guard of the guards there.
/// Returns what was written there since the last asking.
fn arm(first: usize, last: usize, raw: Raw) -> Vec<(usize, u16)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE,
        VirtualQuery,
    };
    let _held = arming();
    let mut late = Vec::new();
    let mut block = first;
    let frame_now = now();
    while block < last {
        // Found unfit lately (`UNFIT_FRAMES`): not asked about again yet.
        if unfit_lately(block, frame_now) {
            block += 1;
            continue;
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize) / BLOCK;
        let modifiers = info.Protect & (PAGE_NOCACHE | PAGE_WRITECOMBINE);
        let fit = info.State == MEM_COMMIT && info.Type == MEM_PRIVATE && info.Protect & !modifiers == PAGE_READWRITE;
        let mut end = last.min(region_end.max(block + 1));
        if !fit {
            note_unfit(block, end, frame_now);
            block = end;
            continue;
        }
        // Not where a held piece or the guards are (theirs is the protection).
        for b in block..end {
            if crate::watch::lazy_any(b * BLOCK, BLOCK) || crate::watch::guards_any(b * BLOCK, BLOCK) {
                if let Some(p) = made(b) {
                    update(p, b, |s| if s & MINE != 0 { s } else { with(s, CLASS_MASK, 0, Class::Card as u32) });
                }
                end = b;
                break;
            }
        }
        if end == block {
            block += 1;
            continue;
        }
        let mods = if modifiers & PAGE_NOCACHE != 0 { NOCACHE } else { 0 } | if modifiers & PAGE_WRITECOMBINE != 0 { WRITE_COMBINE } else { 0 };
        let frame = now();
        let pieces: Vec<&Piece> = (block..end).filter_map(made).collect();
        if pieces.len() != end - block {
            break;
        }
        // Ours before the protection: a fault in between waits for the bit.
        for b in block..end {
            if let Some(p) = piece(b) {
                update(p, b, |s| (s & !(NOCACHE | WRITE_COMBINE)) | MINE | mods);
            }
        }
        let began = clock();
        let mut old = 0;
        // SAFETY: committed private memory of the title's; only its
        // protection changes, and the handler takes the write faults.
        let done = unsafe {
            crate::watch::vprotect(
                (block * BLOCK) as *const _,
                (end - block) * BLOCK,
                PAGE_READONLY | modifiers,
                &mut old,
                crate::watch::Why::AdaptArm,
            )
        } != 0;
        add(C::ArmCalls, 1);
        if let Some(began) = began {
            add(C::ArmNs, began.elapsed().as_nanos() as u64);
        }
        if !done {
            for b in block..end {
                if let Some(p) = piece(b) {
                    update(p, b, |s| s & !MINE);
                }
            }
            block = end;
            continue;
        }
        for b in block..end {
            let Some(p) = piece(b) else { continue };
            update(p, b, |s| {
                let to = if field(s, WRITES_MASK, WRITES_SHIFT) <= 1 { Class::Immutable } else { Class::Cold };
                with_frame(with(s, CLASS_MASK, 0, to as u32), frame)
            });
            p.armed[b % PIECE / 64].fetch_or(1 << (b % 64), Ordering::AcqRel);
            ARMED_NOW.fetch_add(1, Ordering::Relaxed);
        }
        add(C::Armed, (end - block) as u64);
        // Written between the asking and the guard: the journal has it.
        if let Some(found) = raw(block, end)
            && !found.is_empty()
        {
            let mut blocks: Vec<usize> = found.iter().map(|p| p.0).collect();
            blocks.dedup();
            add(C::ArmedWritten, blocks.len() as u64);
            late.extend(found);
        }
        (block..end).for_each(touched);
        block = end;
    }
    late
}

/// The locks of the refresh and fault path counted (`VICTORY_ADAPTIVE_TIMING`).
#[derive(Clone, Copy)]
pub(crate) enum Lock {
    Arming,
    Deferred,
    /// The guards' lock (`crate::watch`): waits only.
    Guards,
}

const LOCKS: usize = Lock::Guards as usize + 1;
const LOCK_NAMES: [&str; LOCKS] = ["arming", "deferred", "guards"];
/// Per lock: times taken, times waited for, ns waited, ns held.
static LOCK_STAT: [[AtomicU64; 4]; LOCKS] = [const { [const { AtomicU64::new(0) }; 4] }; LOCKS];

/// A lock taken by [`lock`], its hold time counted when it is let go.
pub(crate) struct Timed<'a, T> {
    guard: std::sync::MutexGuard<'a, T>,
    which: Lock,
    began: Option<std::time::Instant>,
}

impl<T> std::ops::Deref for Timed<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> std::ops::DerefMut for Timed<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

impl<T> Drop for Timed<'_, T> {
    fn drop(&mut self) {
        if let Some(began) = self.began {
            LOCK_STAT[self.which as usize][3].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// `m` locked; with the clocks on, the waits for it and the time it is held
/// are counted. No lock of ours is held across a clock read but this one.
pub(crate) fn lock<T>(which: Lock, m: &'static Mutex<T>) -> Timed<'static, T> {
    if !timing() {
        return Timed { guard: m.lock().unwrap_or_else(|e| e.into_inner()), which, began: None };
    }
    let stat = &LOCK_STAT[which as usize];
    stat[0].fetch_add(1, Ordering::Relaxed);
    let guard = match m.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            waited(which, Some(began));
            g
        }
    };
    Timed { guard, which, began: Some(std::time::Instant::now()) }
}

/// A wait for `which` that began at `began` is over.
pub(crate) fn waited(which: Lock, began: Option<std::time::Instant>) {
    if let Some(began) = began {
        let stat = &LOCK_STAT[which as usize];
        stat[1].fetch_add(1, Ordering::Relaxed);
        stat[2].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The locks' counters since the last line, per frame.
fn locks(frames: f64) -> String {
    let parts: Vec<String> = (0..LOCKS)
        .map(|k| {
            let t = |i: usize| LOCK_STAT[k][i].swap(0, Ordering::Relaxed) as f64 / frames;
            let (taken, waits, wait_ns, held_ns) = (t(0), t(1), t(2), t(3));
            format!("{} taken {:.0}, waited {:.1} times {:.3} ms, held {:.3} ms", LOCK_NAMES[k], taken, waits, wait_ns / 1e6, held_ns / 1e6)
        })
        .collect();
    format!("adaptive locks per frame: {}", parts.join("; "))
}

/// The parts of the refresh path timed for the line ([`timed`]).
#[derive(Clone, Copy)]
pub(crate) enum Part {
    /// Copy decisions and updates answered or not by a copy's stamp
    /// (`Shadow::stamped_current`; every 16th timed, counted 16 times).
    StampCheck,
    /// `nothing_new` proofs past a missed stamp (every 16th timed).
    Prove,
    /// Updates past a missed stamp: asking (the watch or the guards), then
    /// the walk of the range and the copy.
    UpdateAsk,
    UpdateCopy,
    /// Askings of the kernel ([`ask`]) and of the guards (view memory).
    KernelAsk,
    GuardAsk,
    /// Write faults on view blocks, from the fault to the block open.
    ViewFault,
    /// The end-of-submission guarding of view blocks
    /// (`crate::watch::rearm_deferred`).
    Rearm,
}

const PARTS: usize = Part::Rearm as usize + 1;
const PART_NAMES: [&str; PARTS] =
    ["stamp checks", "proofs past a missed stamp", "updates' askings", "updates' walks and copies", "kernel askings", "guard askings", "view write faults", "end-of-submission guarding"];
/// Per part: [all threads, the submitting thread] x [ns, calls].
static PART_TIME: [[[AtomicU64; 2]; 2]; PARTS] = [const { [const { [const { AtomicU64::new(0) }; 2] }; 2] }; PARTS];

thread_local! {
    /// Whether this thread submits (it made a submission's one asking).
    static SUBMITTER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// This thread submits ([`Part`]'s split).
pub(crate) fn submitting() {
    if on() {
        SUBMITTER.set(true);
    }
}

/// `ns` and `n` calls of `part` on this thread.
pub(crate) fn add_time(part: Part, ns: u64, n: u64) {
    let t = &PART_TIME[part as usize];
    t[0][0].fetch_add(ns, Ordering::Relaxed);
    t[0][1].fetch_add(n, Ordering::Relaxed);
    if SUBMITTER.get() {
        t[1][0].fetch_add(ns, Ordering::Relaxed);
        t[1][1].fetch_add(n, Ordering::Relaxed);
    }
}

/// One call of `part`, begun at `began`.
pub(crate) fn timed(part: Part, began: Option<std::time::Instant>) {
    if let Some(began) = began {
        add_time(part, began.elapsed().as_nanos() as u64, 1);
    }
}

/// Why a copy's stamp did not answer for a range it then walked.
#[derive(Clone, Copy)]
pub(crate) enum Miss {
    /// No stamp of exactly that range (never proved, or put out of its slot).
    NoStamp = 0,
    /// The blocks' counter moved (a note, a bit, a block made read-only or
    /// opened there).
    Counter,
    /// Blocks not known by their bits outside the asking that stands.
    Uncovered,
}

const MISSES: usize = 3;

/// The copies walked since the last line: by copy, its start and size, bytes
/// and walks, ns of the updates' walks, and the misses by why.
struct Walked {
    start: u64,
    len: u64,
    bytes: u64,
    walks: u64,
    ns: u64,
    why: [u64; MISSES],
}

static WALKED: Mutex<Option<std::collections::HashMap<u64, Walked>>> = Mutex::new(None);

/// Copy `id` (`[start, start + len)`) walked `bytes` after its stamp missed
/// for `why`, in `ns` (0: not timed).
pub(crate) fn walked(id: u64, start: u64, len: u64, bytes: usize, ns: u64, why: Miss) {
    // A global lock and a map per walk: only when the clocks run.
    if !on() || !timing() {
        return;
    }
    let mut map = WALKED.lock().unwrap_or_else(|e| e.into_inner());
    let w = map.get_or_insert_with(Default::default).entry(id).or_insert(Walked { start, len, bytes: 0, walks: 0, ns: 0, why: [0; MISSES] });
    w.bytes += bytes as u64;
    w.walks += 1;
    w.ns += ns;
    w.why[why as usize] += 1;
}

/// Copy `id`'s walks by why its stamp missed (tests).
#[cfg(test)]
pub(crate) fn walked_why(id: u64) -> [u64; MISSES] {
    WALKED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&id).map(|w| w.why)).unwrap_or_default()
}

/// Copy `id`'s bytes walked so far (tests).
#[cfg(test)]
pub(crate) fn walked_bytes(id: u64) -> u64 {
    WALKED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&id).map(|w| w.bytes)).unwrap_or_default()
}

/// The ten copies walked most since the last line, per frame.
fn top_walked(frames: f64) -> String {
    let map = WALKED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<(u64, Walked)> = map.into_iter().collect();
    all.sort_unstable_by(|a, b| b.1.bytes.cmp(&a.1.bytes));
    let total: u64 = all.iter().map(|w| w.1.bytes).sum();
    let tops: Vec<String> = all
        .iter()
        .take(10)
        .map(|(id, w)| {
            format!(
                "copy {id} at {:#x} ({:.1} MB): {:.1} MB in {:.1} walks {:.2} ms, missed: no stamp {:.1}, counter moved {:.1}, not covered {:.1}",
                w.start,
                w.len as f64 / 1e6,
                w.bytes as f64 / 1e6 / frames,
                w.walks as f64 / frames,
                w.ns as f64 / 1e6 / frames,
                w.why[0] as f64 / frames,
                w.why[1] as f64 / frames,
                w.why[2] as f64 / frames,
            )
        })
        .collect();
    format!(
        "adaptive copies walked per frame ({} copies, {:.1} MB), the most: {}",
        all.len(),
        total as f64 / 1e6 / frames,
        tops.join("; ")
    )
}

/// The parts' times since the last line, per frame.
fn times(frames: f64) -> String {
    let parts: Vec<String> = (0..PARTS)
        .map(|k| {
            let t = &PART_TIME[k];
            let take = |i: usize, j: usize| t[i][j].swap(0, Ordering::Relaxed) as f64 / frames;
            let (all_ns, all_n, sub_ns, sub_n) = (take(0, 0), take(0, 1), take(1, 0), take(1, 1));
            format!("{} {:.0} in {:.2} ms (submitting thread {:.0} in {:.2} ms)", PART_NAMES[k], all_n, all_ns / 1e6, sub_n, sub_ns / 1e6)
        })
        .collect();
    format!("adaptive time per frame, all threads: {}", parts.join(", "))
}

static LAST: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);

/// Once a frame: a line every few seconds of what the classes cost and saved.
pub(crate) fn presented() {
    if !on() {
        return;
    }
    let frame = now();
    let Ok(mut last) = LAST.try_lock() else { return };
    let (since, before) = *last.get_or_insert((std::time::Instant::now(), frame));
    if since.elapsed() < std::time::Duration::from_secs(5) {
        return;
    }
    *last = Some((std::time::Instant::now(), frame));
    drop(last);
    let frames = (frame - before).max(1) as f64;
    tracing::info!("{}", line(frames));
    {
        // Every protection change of the process, ours and the guards'.
        static SEEN: Mutex<(u64, u64)> = Mutex::new((0, 0));
        let (calls, ns) = (crate::watch::PROTECTS[0].load(Ordering::Relaxed), crate::watch::PROTECTS[1].load(Ordering::Relaxed));
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        // Another line takes (zeroes) these counters now and then: a count
        // below the last one is what came since the zeroing.
        let since = |now: u64, before: u64| if now >= before { now - before } else { now };
        tracing::info!(
            "adaptive VirtualProtect per frame: {:.1} calls, {:.2} ms",
            since(calls, seen.0) as f64 / frames,
            since(ns, seen.1) as f64 / 1e6 / frames
        );
        *seen = (calls, ns);
    }
    tracing::info!("{}", times(frames));
    if timing() {
        tracing::info!("{}", locks(frames));
    }
    tracing::info!("{}", top_walked(frames));
}

/// The counters since the last line, per frame.
fn line(frames: f64) -> String {
    let c: [u64; COUNTERS] = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed));
    let v = |k: C| c[k as usize] as f64 / frames;
    let mb = |k: C| c[k as usize] as f64 / 1e6 / frames;
    let ms = |k: C| c[k as usize] as f64 / 1e6 / frames;
    let classes: Vec<String> = [Class::Hot, Class::Cold, Class::Immutable, Class::Card]
        .iter()
        .map(|&k| {
            let n = IN_CLASS[k as usize].load(Ordering::Relaxed).max(0) as u64;
            format!("{} {} ({:.0} MB)", k.name(), n, (n * BLOCK as u64) as f64 / 1e6)
        })
        .collect();
    format!(
        "adaptive per frame ({frames:.0} frames): asked {:.1} MB, left out read-only {:.1} MB, dirty pages {:.0}; \
         refreshes walked (checked) {:.1} MB, known current by stamp {:.0} copies {:.1} MB; \
         made read-only {:.1} blocks in {:.1} calls {:.3} ms (written before the guard {:.1}); faults {:.1} {:.3} ms; \
         opened by writes not faulting {:.1} in {:.1} calls {:.3} ms; forgotten {:.1}; \
         read-only now {}; {}; transitions hot>cold {:.1} hot>immutable {:.1} cold>hot {:.1} immutable>hot {:.1} >card {:.1}; \
         views: write faults {:.1}, guards left for the end of the submission {:.1}, \
         guarded there {:.1} blocks in {:.1} calls",
        mb(C::Asked),
        mb(C::Skipped),
        v(C::DirtyPages),
        mb(C::Checked),
        v(C::Quiet),
        mb(C::QuietBytes),
        v(C::Armed),
        v(C::ArmCalls),
        ms(C::ArmNs),
        v(C::ArmedWritten),
        v(C::Faults),
        ms(C::FaultNs),
        v(C::Opened),
        v(C::OpenCalls),
        ms(C::OpenNs),
        v(C::Forgotten),
        ARMED_NOW.load(Ordering::Relaxed),
        classes.join(", "),
        v(C::HotCold),
        v(C::HotImmutable),
        v(C::ColdHot),
        v(C::ImmutableHot),
        v(C::ToCard),
        v(C::ViewFaults),
        v(C::Deferred),
        v(C::Rearmed),
        v(C::RearmRuns),
    )
}

#[cfg(test)]
mod tests;
