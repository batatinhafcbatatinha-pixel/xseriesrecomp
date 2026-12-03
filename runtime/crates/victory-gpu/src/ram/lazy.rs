//! `VICTORY_RAM_LAZY`: title memory committed on first touch.
//!
//! The title commits big arenas of its memory at once (run 679: 1,162,
//! 1,277 and 194 MB, among others) and touches a part of them: 3,064 MB of
//! its private memory were committed, 366 MB of it in physical memory. Every
//! committed byte counts in the process's private bytes (the commit charge)
//! whether or not it was ever touched. With this part on, a commit of title
//! memory of [`LAZY_MIN`] or more (`XMemVirtualAlloc` with `MEM_COMMIT`, not
//! a reservation of physical pages) is only reserved, and its range noted
//! here with the protection asked for. The first access to a page of it
//! faults; the handler ([`on_fault`]) commits the 64 KiB chunk around it
//! (only its pages still reserved, so a guard elsewhere keeps its
//! protection) and the access runs again: the title sees zeroed memory, as
//! a fresh commit gives. Write watching works as before (the reservation
//! carries it; a page committed later is watched like the rest).
//!
//! What would not fault: the kernel's writes into title memory (a read into
//! a title buffer) fail on a reserved page instead. They go through
//! `crate::watch::kernel_writing` (file reads, `fread`, the storage
//! queue's reads), which commits the range first ([`commit`]); so do our
//! own writes into title memory through the kernel or the guarded copy
//! (`crate::watch::writing`, `crate::watch::landing`: a title's copy, a host
//! copy's bytes, what shaders wrote). The title's
//! `VirtualProtect` commits its range first, its `VirtualQuery` and
//! `XMemVirtualQuery` report such pages committed ([`query_fix`]), and its
//! frees forget the range ([`forget`]). Our own reads of title memory through
//! the kernel's copy read zeros there, which is what the memory holds.
//!
//! Not with title memory opened in place (`VICTORY_INPLACE`, `VICTORY_PORT_*`,
//! `VICTORY_ZERO_COPY`): a heap opened on an address needs it committed.
//! What can go wrong: a system call other than those above that writes into
//! a title buffer never touched fails (the title sees an error); one more
//! fault per 64 KiB on first touch.

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Commits smaller than this are made as asked.
pub const LAZY_MIN: usize = 1 << 20;

/// What a fault commits at once (clipped to the range and to the pages
/// still reserved).
pub(crate) const CHUNK: usize = 64 << 10;

/// The ranges, by start: (end, protection asked).
static RANGES: RwLock<BTreeMap<usize, (usize, u32)>> = RwLock::new(BTreeMap::new());

/// Moved (under [`RANGES`]' write lock) whenever a range is added or cut.
static GEN: AtomicU64 = AtomicU64::new(0);

/// Whether the switch that keeps [`DONE`] is on (`VICTORY_LAZY_KNOWN`, on
/// unless `0`; read once).
///
/// [`commit`] and [`check_committed`] run before every write of ours or the
/// kernel's into title memory (`crate::watch::writing`, `landing`,
/// `kernel_writing`) and asked Windows about every region of the range each
/// time, though nearly all of it was committed long before: some 27 ms a
/// frame of threads' time in `VirtualQuery` (16 in `commit`, 10 in the
/// check; run 807), and the queries crowded the address space's lock the
/// write-watch askings wait for. With the switch a 64 KiB chunk whose lazy
/// part was committed is remembered here, and asked about no more until its
/// range changes.
fn known_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_KNOWN").is_none_or(|v| v != "0"))
}

/// The 64 KiB chunks whose part in lazy ranges is committed: a bit each, in
/// pieces made on first use and never freed (as `crate::watch`'s `Landed`).
/// A bit is set only after the commit, and only if no range was added or cut
/// since the ranges were read ([`GEN`]); [`reserved`] and [`cut`] clear the
/// bits of the chunks they touch, under the write lock.
struct Done([std::sync::atomic::AtomicPtr<[AtomicU64; Done::WORDS]>; Done::PIECES]);

impl Done {
    /// Chunks of a piece: 2^18 (16 GiB of addresses), in 4,096 words.
    const CHUNKS: usize = 1 << 18;
    const WORDS: usize = Done::CHUNKS / 64;
    /// 2^47 bytes of addresses.
    const PIECES: usize = 1 << 13;

    fn word(&self, chunk: usize, make: bool) -> Option<&AtomicU64> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let place = self.0.get(chunk / Done::CHUNKS)?;
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            if !make {
                return None;
            }
            let made: Box<[AtomicU64; Done::WORDS]> = Box::new([const { AtomicU64::new(0) }; Done::WORDS]);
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
        Some(unsafe { &(&*piece)[chunk % Done::CHUNKS / 64] })
    }

    fn has(&self, chunk: usize) -> bool {
        self.word(chunk, false).is_some_and(|w| w.load(Ordering::Acquire) >> (chunk % 64) & 1 != 0)
    }

    fn set(&self, chunk: usize) {
        if let Some(w) = self.word(chunk, true) {
            w.fetch_or(1 << (chunk % 64), Ordering::AcqRel);
        }
    }

    /// Clears the chunks `[at, end)` touches.
    fn clear(&self, at: usize, end: usize) {
        if end <= at {
            return;
        }
        for chunk in at / CHUNK..end.div_ceil(CHUNK) {
            if let Some(w) = self.word(chunk, false) {
                w.fetch_and(!(1 << (chunk % 64)), Ordering::AcqRel);
            }
        }
    }
}

static DONE: Done = Done([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Done::PIECES]);

/// Sets the bit of `chunk` if the ranges are as they were at `era`.
fn mark_done(chunk: usize, era: u64) {
    let _ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    if GEN.load(Ordering::Acquire) == era {
        DONE.set(chunk);
    }
}

/// Chunks found committed by the bits, and chunks asked about, since the
/// last frame line.
pub(crate) static KNOWN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static ANY: AtomicBool = AtomicBool::new(false);

/// Bytes noted lazily; bytes committed by touch, by kernel writes and calls;
/// faults that committed.
pub(crate) static BOOKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether title commits are lazy: the switch, and no title memory opened
/// in place.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = super::lazy_on();
        let in_place = crate::zerocopy::level() > 0
            || std::env::var_os("VICTORY_INPLACE").is_some_and(|v| v != "0")
            || std::env::var_os("VICTORY_PORT_ALL").is_some_and(|v| v != "0");
        if asked && in_place {
            tracing::warn!("VICTORY_RAM_LAZY is off: title memory is opened in place");
        }
        asked && !in_place
    })
}

/// The range of `ranges` holding `at`: (start, end, protection).
fn holding(ranges: &BTreeMap<usize, (usize, u32)>, at: usize) -> Option<(usize, usize, u32)> {
    ranges.range(..=at).next_back().filter(|(_, (end, _))| at < *end).map(|(&s, &(e, p))| (s, e, p))
}

/// The chunk a fault at `at` commits inside the range `[start, end)`.
pub(crate) fn chunk(at: usize, start: usize, end: usize) -> (usize, usize) {
    let lo = (at & !(CHUNK - 1)).max(start);
    let hi = ((at & !(CHUNK - 1)) + CHUNK).min(end);
    (lo, hi)
}

/// Notes `[at, at + len)` (page-aligned, reserved) as committed on touch
/// with protection `protect`. Ranges it overlaps are replaced.
pub fn reserved(at: usize, len: usize, protect: u32) {
    if len == 0 {
        return;
    }
    let end = at + len;
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    cut(&mut ranges, at, end);
    ranges.insert(at, (end, protect));
    DONE.clear(at, end);
    GEN.fetch_add(1, Ordering::AcqRel);
    ANY.store(true, Ordering::Release);
    BOOKS[0].fetch_add(len as u64, Ordering::Relaxed);
    install();
}

/// Takes `[from, to)` out of `ranges`, keeping what lies outside it.
fn cut(ranges: &mut BTreeMap<usize, (usize, u32)>, from: usize, to: usize) {
    DONE.clear(from, to);
    GEN.fetch_add(1, Ordering::AcqRel);
    let over: Vec<(usize, (usize, u32))> = ranges
        .range(..to)
        .filter(|&(&s, &(e, _))| e > from && s < to)
        .map(|(&s, &v)| (s, v))
        .collect();
    for (s, (e, p)) in over {
        ranges.remove(&s);
        if s < from {
            ranges.insert(s, (from, p));
        }
        if e > to {
            ranges.insert(to, (e, p));
        }
    }
}

/// The title freed or decommitted `[at, at + len)`; `len` 0 (a release):
/// the whole allocation at `at`.
pub fn forget(at: usize, len: usize) {
    if !ANY.load(Ordering::Acquire) {
        return;
    }
    let end = if len == 0 { allocation_end(at) } else { at.saturating_add(len) };
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    cut(&mut ranges, at, end);
}

/// Where the allocation that begins at `at` ends.
fn allocation_end(at: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut end = at;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(end as *const _, &mut m, size_of_val(&m)) } == 0 || m.AllocationBase as usize != at {
            return end.max(at + 1);
        }
        end = m.BaseAddress as usize + m.RegionSize;
    }
}

/// Commits the pages of `[from, to)` that are still reserved, with
/// `protect`; returns the bytes committed (None if a commit failed).
fn commit_reserved(from: usize, to: usize, protect: u32) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualAlloc, VirtualQuery};
    let mut at = from;
    let mut made = 0;
    while at < to {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            return None;
        }
        let run_end = (m.BaseAddress as usize + m.RegionSize).min(to);
        if m.State == MEM_RESERVE {
            // SAFETY: reserved pages of the title's own reservation.
            if unsafe { VirtualAlloc(at as *const _, run_end - at, MEM_COMMIT, protect) }.is_null() {
                return None;
            }
            made += run_end - at;
        }
        at = run_end;
    }
    Some(made)
}

/// Commits what of `[at, at + len)` lies in lazy ranges and is still
/// reserved: before the kernel writes there, or the title changes its
/// protection.
pub fn commit(at: usize, len: usize) {
    if !ANY.load(Ordering::Acquire) || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    if known_on() {
        commit_known(at, end);
        return;
    }
    let parts: Vec<(usize, usize, u32)> = {
        let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
        ranges
            .range(..end)
            .filter(|(_, (e, _))| *e > at)
            .map(|(&s, &(e, p))| (s.max(at), e.min(end), p))
            .collect()
    };
    for (from, to, protect) in parts {
        // (Whole pages.)
        let from = from & !0xfff;
        let to = to.next_multiple_of(0x1000);
        match commit_reserved(from, to, protect) {
            Some(n) => {
                BOOKS[1].fetch_add(n as u64, Ordering::Relaxed);
            }
            None => {
                // A kernel write into these pages will fail, and the title
                // sees an error or loses its bytes: said, never silent.
                static FAILED: AtomicU64 = AtomicU64::new(0);
                let n = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::error!(n, at = format_args!("{from:#x}"), len = to - from, "lazy: a range could not be committed before a write into it");
                }
            }
        }
    }
}

/// [`commit`] with the bits ([`known_on`]): each 64 KiB chunk of `[at, end)`
/// in a lazy range and not known committed has its whole lazy part committed
/// (as a fault does), then is known.
fn commit_known(at: usize, end: usize) {
    // (Chunk, its part in a lazy range, protection), for the chunks not known.
    let (era, todo): (u64, Vec<(usize, usize, usize, u32)>) = {
        let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
        let era = GEN.load(Ordering::Acquire);
        let mut todo = Vec::new();
        let mut known = 0u64;
        for (&s, &(e, p)) in ranges.range(..end).filter(|(_, (e, _))| *e > at) {
            for chunk in s.max(at) / CHUNK..e.min(end).div_ceil(CHUNK) {
                if DONE.has(chunk) {
                    known += 1;
                    continue;
                }
                let (lo, hi) = ((chunk * CHUNK).max(s), ((chunk + 1) * CHUNK).min(e));
                todo.push((chunk, lo, hi, p));
            }
        }
        KNOWN[0].fetch_add(known, Ordering::Relaxed);
        (era, todo)
    };
    KNOWN[1].fetch_add(todo.len() as u64, Ordering::Relaxed);
    for (chunk, lo, hi, protect) in todo {
        match commit_reserved(lo & !0xfff, hi.next_multiple_of(0x1000), protect) {
            Some(n) => {
                BOOKS[1].fetch_add(n as u64, Ordering::Relaxed);
                // Only a chunk wholly inside one range is known by its bit:
                // the part of an edge chunk in a neighbouring range may be
                // reserved still.
                if lo == chunk * CHUNK && hi == (chunk + 1) * CHUNK {
                    mark_done(chunk, era);
                }
            }
            None => {
                static FAILED: AtomicU64 = AtomicU64::new(0);
                let n = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::error!(n, at = format_args!("{lo:#x}"), len = hi - lo, "lazy: a range could not be committed before a write into it");
                }
            }
        }
    }
}

/// Bytes of `[at, at + len)` that lie in lazy ranges and are still only
/// reserved: what a write that does not fault (the kernel's) would fail on.
/// Every entry point that announces such a write ([`commit`]'s callers) must
/// leave this zero.
pub(crate) fn uncommitted(at: usize, len: usize) -> usize {
    use windows_sys::Win32::System::Memory::MEM_RESERVE;
    if !ANY.load(Ordering::Acquire) || len == 0 {
        return 0;
    }
    let end = at.saturating_add(len);
    let parts: Vec<(usize, usize)> = {
        let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
        ranges.range(..end).filter(|(_, (e, _))| *e > at).map(|(&s, &(e, _))| (s.max(at), e.min(end))).collect()
    };
    let mut bytes = 0;
    let known = known_on();
    for (from, to) in parts {
        let mut p = from;
        while p < to {
            if known && DONE.has(p / CHUNK) {
                p = (p / CHUNK + 1) * CHUNK;
                continue;
            }
            let Some(m) = query(p) else { break };
            let run_end = (m.BaseAddress as usize + m.RegionSize).min(to);
            if m.State == MEM_RESERVE {
                bytes += run_end - p;
            }
            p = run_end.max(p + 1);
        }
    }
    bytes
}

/// After an announced write's preparation: the range holds no reserved lazy
/// page (debug builds stop here, release builds say it once).
pub(crate) fn check_committed(who: &str, at: usize, len: usize) {
    let left = uncommitted(at, len);
    if left != 0 {
        debug_assert!(false, "{who}: {left} bytes of [{at:#x}, +{len:#x}) are still reserved lazy pages");
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::error!(who, left, at = format_args!("{at:#x}"), len, "lazy: a write was announced but its range is not committed");
        }
    }
}

/// The title's view of a region the host describes (`State`, `Protect`,
/// `RegionSize` of a `MEMORY_BASIC_INFORMATION`): reserved pages of a lazy
/// range are committed to the title, with the protection it asked for.
/// Returns the fixed (state, protect, region size).
pub fn query_fix(base: usize, state: u32, protect: u32, size: usize) -> (u32, u32, usize) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    if !ANY.load(Ordering::Acquire) || state != MEM_RESERVE {
        return (state, protect, size);
    }
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    match holding(&ranges, base) {
        Some((_, end, asked)) => (MEM_COMMIT, asked, size.min(end - base)),
        None => (state, protect, size),
    }
}

/// The vectored handler: an access violation on a reserved page of a lazy
/// range commits its chunk and runs the access again.
unsafe extern "system" fn on_fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    const ACCESS_VIOLATION: i32 = 0xC000_0005_u32 as i32;
    if !ANY.load(Ordering::Acquire) {
        return CONTINUE_SEARCH;
    }
    // SAFETY: the system passes a valid record.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != ACCESS_VIOLATION || record.NumberParameters < 2 {
        return CONTINUE_SEARCH;
    }
    let at = record.ExceptionInformation[1];
    let (found, era) = {
        let Ok(ranges) = RANGES.try_read() else { return CONTINUE_SEARCH };
        (holding(&ranges, at), GEN.load(Ordering::Acquire))
    };
    let Some((start, end, protect)) = found else { return CONTINUE_SEARCH };
    let (lo, hi) = chunk(at, start, end);
    match commit_reserved(lo & !0xfff, hi.next_multiple_of(0x1000), protect) {
        Some(n) if n > 0 => {
            BOOKS[1].fetch_add(n as u64, Ordering::Relaxed);
            BOOKS[2].fetch_add(1, Ordering::Relaxed);
            if known_on() && lo == at / CHUNK * CHUNK && hi == lo + CHUNK {
                // (A try: the handler must not wait for a writer.)
                if let Ok(_ranges) = RANGES.try_read()
                    && GEN.load(Ordering::Acquire) == era
                {
                    DONE.set(at / CHUNK);
                }
            }
            CONTINUE_EXECUTION
        }
        // Committed already (a guard's fault, or another thread's commit
        // raced this one): the other handlers' business, or run it again.
        Some(_) => {
            if page_committed(at) && !page_guarded(at) {
                CONTINUE_EXECUTION
            } else {
                CONTINUE_SEARCH
            }
        }
        None => CONTINUE_SEARCH,
    }
}

fn query(at: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    (unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0).then_some(m)
}

fn page_committed(at: usize) -> bool {
    query(at).is_some_and(|m| m.State == windows_sys::Win32::System::Memory::MEM_COMMIT)
}

/// Whether the page is protected against something (a guard of ours or the
/// title's): its fault is not a commit race.
fn page_guarded(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, PAGE_READWRITE};
    query(at).is_none_or(|m| m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0)
}

fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
        // SAFETY: a handler that only reads its record and commits pages.
        unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_stay_inside_their_range() {
        assert_eq!(chunk(0x1_2345, 0x1_0000, 0x10_0000), (0x1_0000, 0x2_0000));
        assert_eq!(chunk(0x1_2345, 0x1_1000, 0x1_8000), (0x1_1000, 0x1_8000));
    }

    #[test]
    fn cut_keeps_what_lies_outside() {
        let mut r = BTreeMap::new();
        r.insert(0x1000, (0x9000, 4));
        cut(&mut r, 0x3000, 0x5000);
        assert_eq!(r.into_iter().collect::<Vec<_>>(), [(0x1000, (0x3000, 4)), (0x5000, (0x9000, 4))]);
    }

    /// A reservation noted lazily: a touch commits its chunk (zeroed), the
    /// next chunk stays reserved; a query reports it committed; a kernel
    /// write's range is committed first; a free forgets it.
    #[test]
    fn a_lazy_range_is_committed_on_touch_and_by_the_kernels_writes() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let len = 4 * CHUNK;
        // SAFETY: a reservation of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        reserved(at, len, PAGE_READWRITE);
        let before = BOOKS[1].load(Ordering::Relaxed);
        // SAFETY: inside the lazy range: the fault commits it.
        unsafe {
            assert_eq!(((at + 100) as *const u8).read_volatile(), 0, "zeroed");
            ((at + 200) as *mut u8).write_volatile(7);
            assert_eq!(((at + 200) as *const u8).read_volatile(), 7);
        }
        assert!(page_committed(at));
        assert!(!page_committed(at + CHUNK), "one chunk at a time");
        assert!(BOOKS[1].load(Ordering::Relaxed) >= before + CHUNK as u64);
        // Reported committed to the title.
        let m = query(at + CHUNK).unwrap();
        assert_eq!(m.State, MEM_RESERVE);
        assert_eq!(query_fix(at + CHUNK, m.State, m.Protect, m.RegionSize), (MEM_COMMIT, PAGE_READWRITE, 3 * CHUNK));
        // A kernel write's range.
        commit(at + 2 * CHUNK + 10, 20);
        assert!(page_committed(at + 2 * CHUNK) && !page_committed(at + 3 * CHUNK));
        // Our own write through the kernel (a title's copy into a page it
        // has not touched): committed first, where it failed before.
        crate::watch::writing(at + 3 * CHUNK + 4096, 16);
        assert!(page_committed(at + 3 * CHUNK + 4096));
        // Freed: forgotten.
        forget(at, 0);
        assert!(holding(&RANGES.read().unwrap(), at + 3 * CHUNK).is_none());
        // SAFETY: our own reservation, whole.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// A chunk committed is known by its bit and not asked about again; a
    /// decommit and a new lazy commit of it forget the bit, and the next
    /// announced write commits it again.
    #[test]
    fn a_known_chunk_is_forgotten_when_its_range_changes() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let len = 2 * CHUNK;
        // SAFETY: a reservation of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        reserved(at, len, PAGE_READWRITE);
        assert!(!DONE.has(at / CHUNK));
        commit(at + 10, 20);
        assert!(page_committed(at) && page_committed(at + CHUNK - 4096), "the whole chunk");
        assert!(DONE.has(at / CHUNK) && !DONE.has(at / CHUNK + 1));
        assert_eq!(uncommitted(at, CHUNK), 0);
        // The title gives the chunk back and commits it anew, lazily.
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(at as *mut _, CHUNK, MEM_DECOMMIT) }, 0);
        forget(at, CHUNK);
        reserved(at, CHUNK, PAGE_READWRITE);
        assert!(!DONE.has(at / CHUNK), "a new range forgets its chunks");
        assert_eq!(uncommitted(at, CHUNK), CHUNK);
        commit(at, 1);
        assert!(page_committed(at));
        assert_eq!(uncommitted(at, CHUNK), 0);
        forget(at, 0);
        // SAFETY: our own reservation, whole.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The class, not the instance: a write the kernel makes (here a
    /// cross-process read into our own buffer) fails on a reserved lazy page
    /// unless announced; every announcing entry point (`writing`,
    /// `kernel_writing`, `landing`) leaves its range committed.
    #[test]
    fn every_announcement_of_a_write_that_does_not_fault_commits_its_range() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let source = [0x5au8; 64];
        let kernel_write = |to: usize| {
            let mut done = 0;
            // SAFETY: the kernel writes 64 bytes at `to`, inside our reservation.
            unsafe { ReadProcessMemory(GetCurrentProcess(), source.as_ptr().cast(), to as *mut _, source.len(), &mut done) != 0 }
        };
        let len = 8 * CHUNK;
        // SAFETY: a reservation of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        reserved(at, len, PAGE_READWRITE);
        assert_eq!(uncommitted(at, len), len);
        assert!(!kernel_write(at + 5), "unannounced, the kernel's write fails on a reserved lazy page");
        let entries: [(&str, Box<dyn Fn(usize)>); 3] = [
            ("writing", Box::new(|p| crate::watch::writing(p, 64))),
            ("kernel_writing", Box::new(|p| drop(crate::watch::kernel_writing(p, 64)))),
            ("landing", Box::new(|p| crate::watch::landing(p, 64))),
        ];
        for (k, (who, announce)) in entries.iter().enumerate() {
            let to = at + (1 + 2 * k) * CHUNK + 100;
            assert_eq!(uncommitted(to, 64), 64, "{who}: reserved before");
            announce(to);
            assert_eq!(uncommitted(to, 64), 0, "{who}: committed by the announcement");
            assert!(kernel_write(to), "{who}: the kernel's write goes in");
        }
        forget(at, 0);
        // SAFETY: our own reservation, whole.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}
