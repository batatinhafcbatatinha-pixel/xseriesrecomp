//! Title memory the card only reads, read where the title has it
//! (`VICTORY_ZERO_COPY`, off by default).
//!
//! The title's graphics memory is a pool of physical pages (`xmem`: one
//! pagefile-backed section per allocation, mapped as views wherever the
//! title asks). A window of that memory the card could not take a copy of
//! in its own memory was a second copy in the PC's memory (a shared
//! buffer, read by the card over the bus), refreshed from the title's
//! bytes before every submission: the same bytes twice in RAM, and a
//! refresh pass for nothing.
//!
//! With the switch `xmem` makes the pages many small `SEC_COMMIT` sections
//! ([`split_pages`], `VICTORY_ZERO_COPY_SECTION_MB`, 64 by default), the only
//! kind the host opens as a heap (`OpenExistingHeapFromFileMapping`;
//! opening locks nothing, the heap is the section itself, see
//! `crate::inplace`). Such a window then is one buffer placed in its
//! section's heap over the title's own pages: no copy, no refresh.
//!
//! The host counts and makes resident the whole of an opened heap, not the
//! buffers placed in it (one section of the whole 4 GB pool, opened: the
//! GPU's shared memory went from 0.7 to 7.5 GB, the PC ran out of RAM and
//! lists failed to close). So a section's heap is open only while
//! something placed in it lives ([`Book`]: let go with its last buffer),
//! and the bytes of all heaps open at once are capped
//! (`VICTORY_ZERO_COPY_MB`, 512 by default): past the cap, a copy as
//! before ([`Refused::Cap`]). A window whose title addresses
//! show pages that do not follow one another in the section is cut into
//! runs, one buffer each; an ask that lies in one run gets that run's
//! buffer. Too many runs, an ask that crosses runs, or a root view (no
//! length: it reads to its window's end) that a run does not hold to the
//! end: a copy, as before ([`choose`]).
//!
//! Where a copy is kept although the memory could be read in place:
//! - shaders are declared to write the memory ([`shader_writes`]): what
//!   they write lands in title memory through the copies' fetch today, and
//!   a buffer in place would let later lists read past that order;
//! - the title wrote the memory while a submission that reads it in place
//!   was in the air ([`title_writes`]): the copy made at submission is what
//!   kept that submission's bytes apart from the title's next frame.
//!
//! Both are found as they happen and are kept for good for that memory
//! (the in-place buffers there are let go, the next ask makes a copy). The
//! one submission in the air when a title write is found has read the
//! title's bytes as they were then; the counters on the log line say how
//! often that was.
//!
//! Level 3: a window whose pages are scattered (too many runs, an ask that
//! crosses runs, a root view past its run) is one reserved buffer whose
//! 64 KiB tiles are mapped, run by run, onto the heaps of the sections
//! ([`crate::tilemap`]); holes stay unmapped. Tile mappings into this kind
//! of heap removed the device on one driver, so the first ask runs a probe
//! on a device of its own ([`crate::tilemap::probe`]); if it is not clean the
//! level is 2 for good. A section's heap is opened only when the windows
//! wanted in it are worth the cap (`VICTORY_ZERO_COPY_WORTH`, [`Book::worth`]).
//!
//! Levels: 1 windows (and title buffers) that would be a copy in the PC's
//! memory are in place; 2 also card copies keep no CPU side: what the
//! write watch says the title changed is sent from title memory itself
//! (`crate::shadow::window_no_cpu`, `crate::shadow::buffer_no_cpu`, and the
//! copies made by address).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Heap;

use crate::shadow::Shadow;

/// `VICTORY_ZERO_COPY`: 0 (unset) off; 1 windows and title buffers in
/// place instead of copies in the PC's memory; 2 also card copies without a
/// CPU side; 3 also windows over scattered pages (tile mappings). Read once. The runtime reads it too, to make the physical
/// pages' sections committed.
pub fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_ZERO_COPY").ok().and_then(|v| v.trim().parse().ok()).map_or(0, |v: u8| v.min(3)))
}

/// The cell windows are planned in (as `crate::shadow`'s whole windows).
const CELL: usize = 4 << 20;

/// The most runs a window's cells may be cut into for the window to be in
/// place: past that each ask would be a buffer of its own over a few
/// pages.
const MOST_RUNS: usize = 16;

/// The most runs a tiled window maps (one call each).
const MOST_TILE_RUNS: usize = 1024;

/// The most bytes of one title buffer in place.
const MOST_BUFFER: u64 = 256 << 20;

/// Title memory that shows consecutive bytes of one section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    /// Title address and bytes.
    pub(crate) at: usize,
    pub(crate) len: usize,
    /// The section's handle and the offset of `at` in it.
    pub(crate) section: usize,
    pub(crate) offset: u64,
}

impl Run {
    fn end(&self) -> usize {
        self.at + self.len
    }
}

/// Why a copy is made instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// No view shows the ask's first byte.
    Holes = 0,
    /// The section was made reserved.
    Uncommitted = 1,
    /// More than [`MOST_RUNS`] runs.
    TooManyRuns = 2,
    /// The ask goes on past its run.
    Crosses = 3,
    /// A root view whose run ends before its window does.
    Short = 4,
    /// Shaders write the memory, or the title wrote it while a submission
    /// read it in place.
    Tainted = 5,
    /// The host opened no heap or placed no buffer.
    Host = 6,
    /// Opening the section's heap would pass `VICTORY_ZERO_COPY_MB`.
    Cap = 7,
    /// The windows wanted in a closed section do not yet fill enough of it
    /// to be worth one of the cap's places ([`Book::worth`]).
    Worth = 8,
    /// Tile mappings refused (runs off the tile lines, the probe, the host).
    Tiles = 9,
}

const REFUSED_NAMES: [&str; 10] = [
    "not shown by a view",
    "section reserved",
    "too many runs",
    "ask crosses runs",
    "root view past its run",
    "written by shaders or rewritten in flight",
    "refused by the host",
    "heaps at the cap",
    "section not worth a heap yet",
    "tiles refused",
];

/// `VICTORY_ZERO_COPY_SECTION_MB`: the bytes of each section the title's
/// pages are made of with [`level`] on (64 MiB unless set). Read once.
pub fn section_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = std::env::var("VICTORY_ZERO_COPY_SECTION_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64);
        mb.clamp(1, 1 << 16) << 20
    })
}

/// `VICTORY_ZERO_COPY_WORTH`: a closed section's heap is opened once the
/// windows wanted in it cover a 1/n of it (16 unless set; 0: always). Read
/// once.
fn worth_divisor() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_ZERO_COPY_WORTH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16))
}

/// `VICTORY_ZERO_COPY_MB`: the most bytes of section heaps open at once
/// (512 MiB unless set; 0: none, every ask a copy). Read once.
fn cap_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| std::env::var("VICTORY_ZERO_COPY_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(512) << 20)
}

/// `n` pages as the sections the runtime makes them of with [`level`] on,
/// `per` pages each ([`section_bytes`]) but the last: (first page, pages)
/// of each.
pub fn split_pages(n: usize, per: usize) -> Vec<(usize, usize)> {
    let per = per.max(1);
    (0..n.div_ceil(per)).map(|k| (k * per, per.min(n - k * per))).collect()
}

/// The heaps of the sections open now: opened when a buffer is first
/// placed in a section, let go with its last one, their bytes capped.
/// `H`: the heap (a test's stand-in).
pub(crate) struct Book<H> {
    cap: u64,
    /// Bytes of the heaps open now.
    open: u64,
    /// By section handle: the heap, its bytes, buffers placed in it alive,
    /// and the opening's number (a handle given out again is another
    /// opening: an old buffer's going does not count down the new one).
    sections: std::collections::HashMap<usize, Opened<H>>,
    /// Sections the host opened no heap on.
    refused: std::collections::HashSet<usize>,
    serial: u64,
    /// By closed section: the 64 KiB pages (offsets) the asks so far
    /// wanted in place.
    wanted: std::collections::HashMap<usize, std::collections::HashSet<u64>>,
}

struct Opened<H> {
    heap: H,
    bytes: u64,
    users: u64,
    serial: u64,
}

impl<H: Clone> Book<H> {
    pub(crate) fn new(cap: u64) -> Self {
        Book { cap, open: 0, sections: Default::default(), refused: Default::default(), serial: 0, wanted: Default::default() }
    }

    /// Whether the windows wanted in `section` (`bytes`) are worth its heap:
    /// open already, or the pages asked for (these, `pages`, and those of
    /// earlier asks that were turned down) fill 1/`divisor` of it. A page
    /// asked twice counts once.
    pub(crate) fn worth(&mut self, section: usize, bytes: u64, pages: impl Iterator<Item = u64>, divisor: u64) -> bool {
        if self.sections.contains_key(&section) || divisor == 0 {
            return true;
        }
        let wanted = self.wanted.entry(section).or_default();
        wanted.extend(pages);
        (wanted.len() as u64) * (1 << 16) * divisor >= bytes
    }

    /// The heap of `section` (`bytes`) for one more buffer, and the
    /// opening's number: open already, or opened by `open` if the cap has
    /// room. The last field: opened now.
    pub(crate) fn take(&mut self, section: usize, bytes: u64, open: impl FnOnce() -> Option<H>) -> Result<(H, u64, bool), Refused> {
        if let Some(o) = self.sections.get_mut(&section) {
            o.users += 1;
            return Ok((o.heap.clone(), o.serial, false));
        }
        if self.refused.contains(&section) {
            return Err(Refused::Host);
        }
        if self.open + bytes > self.cap {
            return Err(Refused::Cap);
        }
        let Some(heap) = open() else {
            self.refused.insert(section);
            return Err(Refused::Host);
        };
        self.serial += 1;
        self.open += bytes;
        self.wanted.remove(&section);
        self.sections.insert(section, Opened { heap: heap.clone(), bytes, users: 1, serial: self.serial });
        Ok((heap, self.serial, true))
    }

    /// A buffer of opening `serial` of `section` goes: with the last, the
    /// heap is let go (returned, its bytes no longer counted).
    pub(crate) fn give(&mut self, section: usize, serial: u64) -> Option<H> {
        let o = self.sections.get_mut(&section).filter(|o| o.serial == serial)?;
        o.users = o.users.saturating_sub(1);
        if o.users > 0 {
            return None;
        }
        let o = self.sections.remove(&section)?;
        self.open -= o.bytes;
        Some(o.heap)
    }

    /// The runtime lets go of `section` (its handle may be given out again):
    /// forgotten; buffers still placed in it keep its heap alive.
    pub(crate) fn gone(&mut self, section: usize) {
        self.wanted.remove(&section);
        if let Some(o) = self.sections.remove(&section) {
            self.open -= o.bytes;
        }
        self.refused.remove(&section);
    }

    /// Heaps open now and their bytes.
    pub(crate) fn now(&self) -> (u64, u64) {
        (self.sections.len() as u64, self.open)
    }
}

/// `[at, end)` as runs of consecutive bytes of one section, in address
/// order, cut where the next view does not go on in the same section;
/// holes are left out. `views`: address -> (bytes, section, offset).
pub(crate) fn runs_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, end: usize) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    if at >= end {
        return runs;
    }
    let first = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let from = first.unwrap_or(at);
    for (&base, &(bytes, section, offset)) in views.range(from..end) {
        let (a, e) = (base.max(at), (base + bytes).min(end));
        if a >= e {
            continue;
        }
        let offset = offset + (a - base) as u64;
        match runs.last_mut() {
            Some(r) if r.end() == a && r.section == section && r.offset + r.len as u64 == offset => r.len += e - a,
            _ => runs.push(Run { at: a, len: e - a, section, offset }),
        }
    }
    runs
}

/// The run of `runs` an ask of `[from, to)` is given, which must hold the
/// ask and reach `need` (a root view's window end; `to` otherwise).
pub(crate) fn choose(runs: &[Run], from: usize, to: usize, need: usize) -> Result<usize, Refused> {
    if runs.len() > MOST_RUNS {
        return Err(Refused::TooManyRuns);
    }
    let i = runs.iter().position(|r| r.at <= from && from < r.end()).ok_or(Refused::Holes)?;
    if to > runs[i].end() {
        return Err(Refused::Crosses);
    }
    if need > runs[i].end() {
        return Err(Refused::Short);
    }
    Ok(i)
}

/// The title memory an ask of `[from, to)` plans its window in: the cells
/// it lies in; and what the window must reach (a root view, `unsized`,
/// reads to its cell's end).
pub(crate) fn region(from: usize, to: usize, unsized_ask: bool) -> (usize, usize, usize) {
    let need = if unsized_ask { (from + 1).next_multiple_of(CELL) } else { to };
    (from / CELL * CELL, need.max(to).next_multiple_of(CELL), need)
}

/// Title address ranges kept apart from each other, joined where they
/// touch.
#[derive(Default)]
pub(crate) struct Spans(BTreeMap<u64, u64>);

impl Spans {
    /// Adds `[at, end)`; whether anything was new.
    pub(crate) fn add(&mut self, at: u64, end: u64) -> bool {
        if at >= end || self.covers(at, end) {
            return false;
        }
        let (mut a, mut e) = (at, end);
        let touching: Vec<u64> = self.0.range(..=end).rev().take_while(|(_, to)| **to >= at).map(|(&from, _)| from).collect();
        for from in touching {
            let to = self.0.remove(&from).unwrap_or(from);
            a = a.min(from);
            e = e.max(to);
        }
        self.0.insert(a, e);
        true
    }

    pub(crate) fn touches(&self, at: u64, end: u64) -> bool {
        self.0.range(..end).next_back().is_some_and(|(_, to)| *to > at)
    }

    pub(crate) fn covers(&self, at: u64, end: u64) -> bool {
        self.0.range(..=at).next_back().is_some_and(|(_, to)| *to >= end)
    }
}

/// Memory kept as copies for good ([`Refused::Tainted`]).
static TAINTED: RwLock<Spans> = RwLock::new(Spans(BTreeMap::new()));

/// The sections' heaps open now ([`Book`]).
static HEAPS: std::sync::LazyLock<Mutex<Book<ID3D12Heap>>> = std::sync::LazyLock::new(|| Mutex::new(Book::new(cap_bytes())));

fn heaps() -> std::sync::MutexGuard<'static, Book<ID3D12Heap>> {
    HEAPS.lock().unwrap_or_else(|e| e.into_inner())
}

/// What is in place: the windows by (title address, bytes) of their runs.
static WINDOWS: RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = RwLock::new(BTreeMap::new());

/// What is in place, by the copy's number: its title range and its
/// section's bytes.
#[derive(Clone)]
struct Placed {
    at: u64,
    len: u64,
    /// The runs it shows: (section, offset in it, bytes).
    runs: Vec<(usize, u64, u64)>,
    /// The openings of the sections' heaps it is placed in ([`Book`]):
    /// (section, serial), one for each section.
    holds: Vec<(usize, u64)>,
}

static PLACED: RwLock<BTreeMap<u64, Placed>> = RwLock::new(BTreeMap::new());

/// Submissions in the air that read memory in place: by (section, offset)
/// of the run, its end in the section, the newest submission that read it,
/// and the title range. Only those not finished are kept (pruned at each
/// submission), so a title write looks at a few.
static FLYING: RwLock<BTreeMap<(usize, u64), (u64, u64, u64, u64)>> = RwLock::new(BTreeMap::new());
static FLYING_N: AtomicU64 = AtomicU64::new(0);
/// The longest run in [`FLYING`].
static FLYING_LONGEST: AtomicU64 = AtomicU64::new(0);

/// Since the start: windows placed, their bytes, title buffers placed,
/// their bytes (now, counted down as they go); asks refused, by
/// [`Refused`]; regions by runs (1, 2-4, 5-16, more); taints by shader
/// writes, by title writes in flight; section heaps opened and their bytes;
/// asks; asks found; section heaps let go and their bytes.
static STATS: [AtomicU64; 28] = [const { AtomicU64::new(0) }; 28];
const S_REFUSED: usize = 4;
const S_RUNS: usize = 14;
const S_SHADER: usize = 18;
const S_FLIGHT: usize = 19;
const S_SECTIONS: usize = 20;
const S_SECTION_BYTES: usize = 21;
const S_ASKS: usize = 22;
const S_HITS: usize = 23;
const S_CLOSED: usize = 24;
const S_CLOSED_BYTES: usize = 25;
/// Tiled windows made, and their bytes.
const S_TILED: usize = 26;
const S_TILED_BYTES: usize = 27;

fn refused(why: Refused) -> Option<Arc<Shadow>> {
    STATS[S_REFUSED + why as usize].fetch_add(1, Ordering::Relaxed);
    None
}

fn runs_counted(n: usize) {
    let k = match n {
        0 | 1 => 0,
        2..=4 => 1,
        5..=MOST_RUNS => 2,
        _ => 3,
    };
    STATS[S_RUNS + k].fetch_add(1, Ordering::Relaxed);
}

/// The heap of `section` for one more buffer, opened if it is not and the
/// cap and the worth allow: the heap and the opening's number. `pages`: the
/// section's 64 KiB pages (offsets) the buffer shows.
fn acquire(section: usize, pages: impl Iterator<Item = u64>, device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Result<(ID3D12Heap, u64), Refused> {
    let Some((true, bytes)) = crate::inplace::section_committed(section) else {
        return Err(Refused::Uncommitted);
    };
    let mut book = heaps();
    if !book.worth(section, bytes, pages, worth_divisor()) {
        return Err(Refused::Worth);
    }
    let (heap, serial, opened) = book.take(section, bytes, || match crate::inplace::open(device, crate::inplace::From::Section(section)) {
        Ok(heap) => Some(heap),
        Err(e) => {
            tracing::warn!(section = format_args!("{:#x}", section), error = %e, "zero copy: the host opened no heap on a section of the title's pages");
            None
        }
    })?;
    let now = book.now();
    drop(book);
    if opened {
        let n = STATS[S_SECTIONS].fetch_add(1, Ordering::Relaxed) + 1;
        STATS[S_SECTION_BYTES].fetch_add(bytes, Ordering::Relaxed);
        if n <= 4 || n.is_power_of_two() {
            tracing::info!(section = format_args!("{:#x}", section), bytes, n, open = now.0, open_mb = now.1 >> 20, "zero copy: a section of the title's pages opened as a host heap");
        }
    }
    Ok((heap, serial))
}

/// The pages of a run, as offsets in its section.
fn pages_of(offset: u64, len: u64) -> impl Iterator<Item = u64> {
    (offset >> 16..(offset + len).div_ceil(1 << 16)).map(|p| p << 16)
}

/// A buffer over `run` in its section's heap (opened if it is not, within
/// the cap), and the opening's number: given back with [`release`] when
/// the buffer goes.
fn place(run: &Run) -> Result<(crate::inplace::Placed, u64), Refused> {
    let device = crate::host::host().ok_or(Refused::Host)?.device.clone();
    let (heap, serial) = acquire(run.section, pages_of(run.offset, run.len as u64), &device)?;
    let buffer = crate::inplace::place(&device, &heap, run.offset, run.len as u64).map_err(|e| {
        if STATS[S_REFUSED + Refused::Host as usize].load(Ordering::Relaxed) < 8 {
            tracing::warn!(at = format_args!("{:#x}", run.at), len = run.len, error = %e, "zero copy: no buffer placed over title memory: a copy instead");
        }
        release(run.section, serial);
        Refused::Host
    })?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Ok((crate::inplace::Placed { buffer, heaps: vec![heap], gpu, bias: 0 }, serial))
}

/// A window `[at, end)` over scattered pages (`runs`, its runs): a reserved
/// buffer, its tiles mapped onto the heaps of the runs' sections, holes left
/// unmapped. The openings taken, one for each section.
fn place_tiled(at: usize, end: usize, runs: &[Run]) -> Result<(crate::inplace::Placed, Vec<(usize, u64)>), Refused> {
    let tiles = crate::tilemap::tile_runs(runs, at).ok_or(Refused::Tiles)?;
    let device = crate::host::host().ok_or(Refused::Host)?.device.clone();
    let flags = crate::tilemap::usable(&device).ok_or(Refused::Tiles)?;
    let mut sections: Vec<usize> = runs.iter().map(|r| r.section).collect();
    sections.sort_unstable();
    sections.dedup();
    // Every section's heap, or none: those taken are given back on a refusal.
    let mut held: Vec<(usize, ID3D12Heap, u64)> = Vec::new();
    let mut verdict = Ok(());
    for &section in &sections {
        let pages: Vec<u64> = runs.iter().filter(|r| r.section == section).flat_map(|r| pages_of(r.offset, r.len as u64)).collect();
        match acquire(section, pages.into_iter(), &device) {
            Ok((heap, serial)) => held.push((section, heap, serial)),
            Err(why) => {
                verdict = Err(why);
                break;
            }
        }
    }
    let give_back = |held: &[(usize, ID3D12Heap, u64)]| held.iter().for_each(|(section, _, serial)| release(*section, *serial));
    if let Err(why) = verdict {
        give_back(&held);
        return Err(why);
    }
    let made = (|| {
        let buffer = crate::tilemap::reserve(&device, (end - at) as u64, flags).map_err(|e| format!("no reserved buffer: {e}"))?;
        let maps: Vec<_> = tiles.iter().filter_map(|t| held.iter().find(|h| h.0 == t.section).map(|h| (*t, h.1.clone()))).collect();
        crate::tilemap::map(&device, &buffer, &maps).map_err(|e| format!("mapping: {e}"))?;
        Ok::<_, String>(buffer)
    })();
    match made {
        Ok(buffer) => {
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let heaps = held.iter().map(|h| h.1.clone()).collect();
            Ok((crate::inplace::Placed { buffer, heaps, gpu, bias: 0 }, held.iter().map(|h| (h.0, h.2)).collect()))
        }
        Err(why) => {
            if STATS[S_REFUSED + Refused::Tiles as usize].load(Ordering::Relaxed) < 8 {
                tracing::warn!(at = format_args!("{at:#x}"), bytes = end - at, why = %why, "zero copy: no tiled window over scattered title pages: a copy instead");
            }
            give_back(&held);
            Err(Refused::Tiles)
        }
    }
}

/// A buffer [`place`] made in opening `serial` of `section` goes: the
/// section's heap is let go with its last one (buffers still held by lists
/// or descriptors hold the heap until they go).
fn release(section: usize, serial: u64) {
    let gone = heaps().give(section, serial);
    if let Some(heap) = gone {
        STATS[S_CLOSED].fetch_add(1, Ordering::Relaxed);
        // SAFETY: a live heap.
        STATS[S_CLOSED_BYTES].fetch_add(unsafe { heap.GetDesc() }.SizeInBytes, Ordering::Relaxed);
    }
}

fn tainted(at: u64, end: u64) -> bool {
    TAINTED.read().unwrap_or_else(|e| e.into_inner()).touches(at, end)
}

fn noted(shadow: &Arc<Shadow>, at: u64, len: u64, runs: &[Run], holds: Vec<(usize, u64)>) {
    PLACED.write().unwrap_or_else(|e| e.into_inner()).insert(
        shadow.id(),
        Placed { at, len, runs: runs.iter().map(|r| (r.section, r.offset, r.len as u64)).collect(), holds },
    );
}

/// The window in place made for an ask of title memory `[from, to)`
/// outside buffers (`unsized_ask`: a root view), if there is one. Asked
/// before the copies are looked at.
pub(crate) fn found(from: u64, to: u64, unsized_ask: bool) -> Option<Arc<Shadow>> {
    if level() == 0 || STATS[0].load(Ordering::Relaxed) == 0 {
        return None;
    }
    let (from, to) = (from as usize, (to as usize).max(from as usize + 1));
    let need = if unsized_ask { region(from, to, true).2 } else { to };
    let windows = WINDOWS.read().unwrap_or_else(|e| e.into_inner());
    let (_, shadow) = windows
        .range(..=(from as u64, u64::MAX))
        .rev()
        .take(MOST_RUNS)
        .find(|((at, len), _)| *at as usize <= from && (at + len) as usize >= need.max(to))?;
    STATS[S_HITS].fetch_add(1, Ordering::Relaxed);
    Some(shadow.clone())
}

/// Whether a window in place holds title memory `[at, end)` whole (and, if
/// `tail`, ends where `end` does: a root view there reads no further).
pub(crate) fn holds(at: u64, end: u64, tail: bool) -> bool {
    if level() == 0 || STATS[0].load(Ordering::Relaxed) == 0 {
        return false;
    }
    let windows = WINDOWS.read().unwrap_or_else(|e| e.into_inner());
    span_holds(windows.range(..=(at, u64::MAX)).rev().take(MOST_RUNS).map(|(k, _)| *k), at, end, tail)
}

/// Whether one of `windows` (start, bytes) holds `[at, end)` whole, and with
/// `tail` ends at `end`.
fn span_holds(mut windows: impl Iterator<Item = (u64, u64)>, at: u64, end: u64, tail: bool) -> bool {
    windows.any(|(from, len)| from <= at && from + len >= end && (!tail || from + len == end))
}

/// The window in place for an ask of title memory `[from, to)` outside
/// buffers (`unsized_ask`: a root view) that no window holds yet, if
/// [`level`] asks for it and the memory can be: `None` leaves the caller
/// to make a copy. Only where the copy would have no side in the card's
/// memory (`card_room`).
pub(crate) fn window(from: u64, to: u64, unsized_ask: bool, card_room: impl Fn(u64) -> bool) -> Option<Arc<Shadow>> {
    if level() == 0 {
        return None;
    }
    if let Some(shadow) = found(from, to, unsized_ask) {
        return Some(shadow);
    }
    let (from, to) = (from as usize, (to as usize).max(from as usize + 1));
    STATS[S_ASKS].fetch_add(1, Ordering::Relaxed);
    // (No `settle` here: the caller holds the copies' table.)
    let (lo, hi, need) = region(from, to, unsized_ask);
    if tainted(from as u64, need.max(to) as u64) {
        return refused(Refused::Tainted);
    }
    let runs = crate::inplace::runs_in(lo, hi);
    runs_counted(runs.len());
    let i = match choose(&runs, from, to, need) {
        Ok(i) => i,
        Err(why @ (Refused::TooManyRuns | Refused::Crosses | Refused::Short)) if tiles_on() => {
            return tiled(from, to, lo, hi, &runs, why, card_room);
        }
        Err(why) => return refused(why),
    };
    let run = runs[i];
    // With room on the card the copy goes there: read from the card's own
    // memory, not over the bus.
    if card_room(((need.max(to) - from) as u64).next_multiple_of(1 << 16)) {
        return None;
    }
    let mut windows = WINDOWS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = windows.get(&(run.at as u64, run.len as u64)) {
        return Some(shadow.clone());
    }
    let (placed, serial) = match place(&run) {
        Ok(placed) => placed,
        Err(why) => return refused(why),
    };
    crate::inplace::counted(true, run.len as u64);
    let shadow = Arc::new(Shadow::placed(placed, run.at as u64, run.len as u64, true));
    noted(&shadow, run.at as u64, run.len as u64, &[run], vec![(run.section, serial)]);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(run.len as u64, Ordering::Relaxed);
    windows.insert((run.at as u64, run.len as u64), shadow.clone());
    Some(shadow)
}

/// Level 3 asked for and the probe has not said no.
fn tiles_on() -> bool {
    level() >= 3 && !crate::tilemap::failed()
}

/// The window of the ask `[from, to)` over scattered pages (level 3): the
/// region `[lo, hi)` as a reserved buffer mapped onto its `runs`. The ask
/// must lie over mapped pages; holes elsewhere in the region (a root view's
/// tail) read as zeros, as the copy's absent pages do. At most
/// [`MOST_TILE_RUNS`] runs.
fn tiled(from: usize, to: usize, lo: usize, hi: usize, runs: &[Run], why: Refused, card_room: impl Fn(u64) -> bool) -> Option<Arc<Shadow>> {
    if runs.len() > MOST_TILE_RUNS {
        return refused(why);
    }
    if !crate::tilemap::covers(runs, from, to) {
        return refused(Refused::Holes);
    }
    if card_room(((hi - from) as u64).next_multiple_of(1 << 16)) {
        return None;
    }
    let mut windows = WINDOWS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = windows.get(&(lo as u64, (hi - lo) as u64)) {
        return Some(shadow.clone());
    }
    let (placed, holds) = match place_tiled(lo, hi, runs) {
        Ok(placed) => placed,
        Err(why) => return refused(why),
    };
    crate::inplace::counted(true, (hi - lo) as u64);
    let shadow = Arc::new(Shadow::placed(placed, lo as u64, (hi - lo) as u64, true));
    noted(&shadow, lo as u64, (hi - lo) as u64, runs, holds);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add((hi - lo) as u64, Ordering::Relaxed);
    STATS[S_TILED].fetch_add(1, Ordering::Relaxed);
    STATS[S_TILED_BYTES].fetch_add(runs.iter().map(|r| r.len as u64).sum::<u64>(), Ordering::Relaxed);
    windows.insert((lo as u64, (hi - lo) as u64), shadow.clone());
    Some(shadow)
}

/// A title buffer `[start, start + len)` in place, if [`level`] asks for
/// it, its memory is one run of a committed section and nothing keeps it a
/// copy. For a buffer whose copy would be in the PC's memory alone.
pub(crate) fn buffer(start: u64, len: u64) -> Option<Arc<Shadow>> {
    if level() == 0 || len == 0 || len > MOST_BUFFER {
        return None;
    }
    // The heap's buffers begin on its 64 KiB lines.
    let at = start & !0xffff;
    let end = (start + len).next_multiple_of(1 << 16);
    if tainted(at, end) {
        return refused(Refused::Tainted);
    }
    let runs = crate::inplace::runs_in(at as usize, end as usize);
    if runs.len() != 1 || runs[0].at != at as usize || runs[0].len != (end - at) as usize {
        return refused(if runs.is_empty() { Refused::Holes } else { Refused::Crosses });
    }
    let run = runs[0];
    let (mut placed, serial) = match place(&run) {
        Ok(placed) => placed,
        Err(why) => return refused(why),
    };
    placed.gpu += start - at;
    placed.bias = start - at;
    crate::inplace::counted(false, len);
    STATS[2].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(len, Ordering::Relaxed);
    let shadow = Arc::new(Shadow::placed(placed, start, len, false));
    noted(&shadow, run.at as u64, run.len as u64, &[run], vec![(run.section, serial)]);
    Some(shadow)
}

/// A copy in place is dropped (`Shadow`'s drop).
pub(crate) fn dropped(id: u64, window: bool, len: u64) {
    let placed = PLACED.write().unwrap_or_else(|e| e.into_inner()).remove(&id);
    if let Some(p) = placed {
        for (section, serial) in p.holds {
            release(section, serial);
        }
        let at = if window { 0 } else { 2 };
        let _ = STATS[at].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(1)));
        let _ = STATS[at + 1].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(len)));
    }
}

/// What is in place over `[at, at + len)` is let go: the title shows other
/// pages there, or the memory is to be a copy from now on. Copies that
/// hold them (descriptor slots, lists) keep them until they go.
pub(crate) fn let_go(at: u64, len: u64) {
    if level() == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let gone: Vec<Arc<Shadow>> = {
        let mut windows = WINDOWS.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = windows.range(..(end, 0)).filter(|(k, _)| k.0 + k.1 > at).map(|(k, _)| *k).collect();
        keys.into_iter().filter_map(|k| windows.remove(&k)).collect()
    };
    for shadow in gone {
        crate::host::retire(shadow);
    }
}

/// The runtime lets go of `section`: its heap goes when the last buffer
/// placed in it does.
pub(crate) fn section_gone(section: usize) {
    if level() == 0 {
        return;
    }
    heaps().gone(section);
}

/// Memory to be a copy from now on: noted, and what is in place there let
/// go (windows here, title buffers in `crate::shadow`).
fn taint(at: u64, end: u64, stat: usize) {
    if !TAINTED.write().unwrap_or_else(|e| e.into_inner()).add(at, end) {
        return;
    }
    let n = STATS[stat].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::info!(
            at = format_args!("{at:#x}"),
            bytes = end - at,
            n,
            "zero copy: title memory kept as a copy from now on: {}",
            if stat == S_SHADER { "shaders write it" } else { "the title wrote it while a submission read it in place" }
        );
    }
    let_go(at, end - at);
    crate::shadow::in_place_let_go(at, end - at);
}

/// Shaders may write title memory `[at, at + len)` (any copy's declared
/// writes): kept as a copy from now on.
pub(crate) fn shader_writes(at: u64, len: u64) {
    if level() == 0 || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    if TAINTED.read().unwrap_or_else(|e| e.into_inner()).covers(at, end) {
        return;
    }
    taint(at, end, S_SHADER);
}

/// A submission begins (`this`, its number): what of it reads memory in
/// place is noted as in the air, and the write watch is asked about it so
/// that a title write there while it runs is seen ([`title_writes`]).
pub(crate) fn submitting(shadows: impl Iterator<Item = u64>, this: u64) {
    if level() == 0 {
        return;
    }
    settle();
    let finished = crate::host::submissions().1;
    let ids: Vec<u64> = shadows.collect();
    let placed: Vec<Placed> = {
        let p = PLACED.read().unwrap_or_else(|e| e.into_inner());
        ids.iter().filter_map(|id| p.get(id).cloned()).collect()
    };
    let mut flying = FLYING.write().unwrap_or_else(|e| e.into_inner());
    flying.retain(|_, f| f.1 > finished);
    for p in &placed {
        for &(section, offset, len) in &p.runs {
            // (A tiled window's title span is the whole window: a write in
            // any of its runs lets all of it go.)
            let entry = flying.entry((section, offset)).or_insert((offset + len, this, p.at, p.len));
            entry.0 = entry.0.max(offset + len);
            entry.1 = this;
            if FLYING_LONGEST.load(Ordering::Relaxed) < len {
                FLYING_LONGEST.fetch_max(len, Ordering::Relaxed);
            }
        }
    }
    FLYING_N.store(flying.len() as u64, Ordering::Release);
    drop(flying);
    // Guards on the pages again: the title's next write there faults.
    for p in placed {
        let _ = crate::watch::writes(p.at as usize, (p.at + p.len) as usize, true);
    }
}

/// The title (or the kernel for it, or the runtime) writes title memory
/// `[at, at + len)`: if a submission still in the air reads it in place,
/// that memory is kept as a copy from now on. Called from the write fault
/// handler: takes only read locks, allocates nothing on the quick path.
pub(crate) fn title_writes(at: usize, len: usize) {
    if FLYING_N.load(Ordering::Acquire) == 0 {
        return;
    }
    let finished = crate::host::submissions().1;
    let longest = FLYING_LONGEST.load(Ordering::Relaxed);
    let mut hit: Option<(u64, u64)> = None;
    let mut page = at & !0xffff;
    let end = at.saturating_add(len.max(1));
    while page < end && hit.is_none() {
        if let Some((section, offset)) = crate::inplace::section_at(page) {
            let flying = FLYING.read().unwrap_or_else(|e| e.into_inner());
            let lo = (section, offset.saturating_sub(longest));
            hit = flying
                .range(lo..=(section, offset))
                .find(|(_, f)| f.0 > offset && f.1 > finished)
                .map(|(_, f)| (f.2, f.2 + f.3));
        }
        page += 1 << 16;
    }
    if let Some(span) = hit {
        // Taken up outside the fault ([`settle`]): letting go takes the
        // copies' locks.
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(span);
        PENDING_N.fetch_add(1, Ordering::Release);
    }
}

/// Title writes found in flight, not yet taken up.
static PENDING: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static PENDING_N: AtomicU64 = AtomicU64::new(0);

/// Takes up what [`title_writes`] found.
fn settle() {
    if PENDING_N.load(Ordering::Acquire) == 0 {
        return;
    }
    let found = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    PENDING_N.store(0, Ordering::Release);
    for (a, e) in found {
        taint(a, e, S_FLIGHT);
    }
}

/// The line of what is in place, every ten seconds while [`level`] is on.
pub(crate) fn tick() {
    if level() == 0 {
        return;
    }
    // Level 3 asks the card about tile mappings before the first window
    // (once, on a device of its own); a bad answer is level 2 from then on.
    if level() >= 3 && let Some(host) = crate::host::host() {
        let _ = crate::tilemap::usable(&host.device);
    }
    settle();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let (open, open_bytes) = heaps().now();
    let refused: Vec<String> = (0..REFUSED_NAMES.len())
        .filter(|&k| s[S_REFUSED + k] != 0)
        .map(|k| format!("{} {}", REFUSED_NAMES[k], s[S_REFUSED + k]))
        .collect();
    tracing::info!(
        "zero copy (VICTORY_ZERO_COPY={}): {} windows in place {} MB, {} title buffers in place {} MB (no copy in the PC's memory, no refresh); \
         section heaps: {} open now ({} MB of a cap of {} MB), {} opened ({} MB), {} let go ({} MB), {} copies at the cap, {} windows tiled ({} MB shown); asks {} made, {} found; regions by runs: 1: {}, 2-4: {}, 5-16: {}, more: {}; copies instead: {}; \
         kept as copies: {} ranges written by shaders, {} rewritten in flight; {} runs in the air",
        level(),
        s[0],
        s[1] >> 20,
        s[2],
        s[3] >> 20,
        open,
        open_bytes >> 20,
        cap_bytes() >> 20,
        s[S_SECTIONS],
        s[S_SECTION_BYTES] >> 20,
        s[S_CLOSED],
        s[S_CLOSED_BYTES] >> 20,
        s[S_REFUSED + Refused::Cap as usize],
        s[S_TILED],
        s[S_TILED_BYTES] >> 20,
        s[S_ASKS],
        s[S_HITS],
        s[S_RUNS],
        s[S_RUNS + 1],
        s[S_RUNS + 2],
        s[S_RUNS + 3],
        if refused.is_empty() { "none".to_owned() } else { refused.join(", ") },
        s[S_SHADER],
        s[S_FLIGHT],
        FLYING_N.load(Ordering::Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: usize = 64 << 10;

    fn views(list: &[(usize, usize, usize, u64)]) -> BTreeMap<usize, (usize, usize, u64)> {
        list.iter().map(|&(at, bytes, section, offset)| (at, (bytes, section, offset))).collect()
    }

    #[test]
    fn views_that_go_on_in_one_section_are_one_run() {
        // Two views, the second going on where the first ends in the section.
        let v = views(&[(0x10_0000, 2 * K, 7, 0), (0x10_0000 + 2 * K, 3 * K, 7, 2 * K as u64)]);
        let runs = runs_in(&v, 0x10_0000, 0x10_0000 + 5 * K);
        assert_eq!(runs, vec![Run { at: 0x10_0000, len: 5 * K, section: 7, offset: 0 }]);
        // Asked from inside the first view: the run starts at the ask.
        let runs = runs_in(&v, 0x10_0000 + K, 0x10_0000 + 4 * K);
        assert_eq!(runs, vec![Run { at: 0x10_0000 + K, len: 3 * K, section: 7, offset: K as u64 }]);
    }

    #[test]
    fn scattered_pages_and_holes_cut_runs() {
        let base = 0x20_0000;
        let v = views(&[
            (base, K, 1, 5 * K as u64),          // page 5
            (base + K, K, 1, 6 * K as u64),      // page 6: goes on
            (base + 2 * K, K, 1, 9 * K as u64),  // page 9: a jump
            (base + 3 * K, K, 2, 10 * K as u64), // another section
            // a hole at base + 4K
            (base + 5 * K, 2 * K, 2, 0),
        ]);
        let runs = runs_in(&v, base, base + 7 * K);
        assert_eq!(
            runs,
            vec![
                Run { at: base, len: 2 * K, section: 1, offset: 5 * K as u64 },
                Run { at: base + 2 * K, len: K, section: 1, offset: 9 * K as u64 },
                Run { at: base + 3 * K, len: K, section: 2, offset: 10 * K as u64 },
                Run { at: base + 5 * K, len: 2 * K, section: 2, offset: 0 },
            ]
        );
        // Asks: inside one run; across two; in the hole; a root view.
        assert_eq!(choose(&runs, base + 100, base + 2 * K, base + 2 * K), Ok(0));
        assert_eq!(choose(&runs, base + K, base + 3 * K, base + 3 * K), Err(Refused::Crosses));
        assert_eq!(choose(&runs, base + 4 * K, base + 4 * K + 16, base + 4 * K + 16), Err(Refused::Holes));
        assert_eq!(choose(&runs, base + 5 * K, base + 5 * K + 16, base + 8 * K), Err(Refused::Short));
        assert_eq!(choose(&runs, base + 5 * K, base + 5 * K + 16, base + 7 * K), Ok(3));
        // Nothing mapped at all.
        assert!(runs_in(&BTreeMap::new(), base, base + K).is_empty());
    }

    #[test]
    fn too_many_runs_make_a_copy() {
        // Every page from somewhere else: 17 runs.
        let list: Vec<(usize, usize, usize, u64)> = (0..17).map(|k| (k * K, K, 3, (2 * k * K) as u64)).collect();
        let v = views(&list);
        let runs = runs_in(&v, 0, 17 * K);
        assert_eq!(runs.len(), 17);
        assert_eq!(choose(&runs, 0, 16, 16), Err(Refused::TooManyRuns));
        // Sixteen are still in place.
        assert_eq!(choose(&runs[..16], K, K + 16, K + 16), Ok(1));
    }

    #[test]
    fn root_views_need_their_cell_to_the_end() {
        let (lo, hi, need) = region(CELL + 0x100, CELL + 0x200, true);
        assert_eq!((lo, hi, need), (CELL, 2 * CELL, 2 * CELL));
        let (lo, hi, need) = region(CELL + 0x100, CELL + 0x200, false);
        assert_eq!((lo, hi, need), (CELL, 2 * CELL, CELL + 0x200));
        // An ask over a cell's line plans in both cells.
        let (lo, hi, _) = region(2 * CELL - 16, 2 * CELL + 16, false);
        assert_eq!((lo, hi), (CELL, 3 * CELL));
    }

    #[test]
    fn pages_split_into_sections_cover_them_once() {
        // 64 MiB sections are 1024 pages.
        assert_eq!(split_pages(1, 1024), vec![(0, 1)]);
        assert_eq!(split_pages(1024, 1024), vec![(0, 1024)]);
        assert_eq!(split_pages(1025, 1024), vec![(0, 1024), (1024, 1)]);
        assert!(split_pages(0, 1024).is_empty());
        // The pool of the measured run: 4,170,186,752 bytes.
        let n = 4_170_186_752usize >> 16;
        let parts = split_pages(n, 1024);
        assert_eq!(parts.len(), n.div_ceil(1024));
        assert!(parts[..parts.len() - 1].iter().all(|p| p.1 == 1024));
        let mut next = 0;
        for &(first, pages) in &parts {
            assert_eq!(first, next);
            assert!(pages > 0 && pages <= 1024);
            next = first + pages;
        }
        assert_eq!(next, n);
    }

    const MB: u64 = 1 << 20;

    #[test]
    fn heaps_open_with_their_first_buffer_and_go_with_their_last() {
        let mut book: Book<u32> = Book::new(512 * MB);
        let mut opens = 0;
        let mut open = |h: u32| {
            opens += 1;
            move || Some(h)
        };
        let (h, s1, new) = book.take(10, 64 * MB, open(1)).unwrap();
        assert!(new && h == 1);
        // A second buffer in the same section: the same heap, not opened again.
        let (h, s1b, new) = book.take(10, 64 * MB, || panic!("opened twice")).unwrap();
        assert!(!new && h == 1 && s1b == s1);
        let (_, s2, _) = book.take(20, 64 * MB, open(2)).unwrap();
        assert_eq!(book.now(), (2, 128 * MB));
        // One of two buffers goes: still open.
        assert_eq!(book.give(10, s1), None);
        assert_eq!(book.now(), (2, 128 * MB));
        // The last goes: let go, its bytes free for others.
        assert_eq!(book.give(10, s1), Some(1));
        assert_eq!(book.now(), (1, 64 * MB));
        // Opened again later: a new opening.
        let (_, s1c, new) = book.take(10, 64 * MB, open(3)).unwrap();
        assert!(new && s1c != s1);
        // A buffer of the old opening going does not count the new one down.
        assert_eq!(book.give(10, s1), None);
        assert_eq!(book.now(), (2, 128 * MB));
        assert_eq!(book.give(20, s2), Some(2));
        assert_eq!(book.give(10, s1c), Some(3));
        assert_eq!(book.now(), (0, 0));
        assert_eq!(opens, 3);
    }

    #[test]
    fn heaps_past_the_cap_are_copies_until_room_is_made() {
        let mut book: Book<u32> = Book::new(128 * MB);
        let (_, a, _) = book.take(1, 64 * MB, || Some(1)).unwrap();
        let (_, _, _) = book.take(2, 64 * MB, || Some(2)).unwrap();
        // A third section passes the cap: refused without opening.
        assert_eq!(book.take(3, 64 * MB, || panic!("opened past the cap")).map(|t| t.0), Err(Refused::Cap));
        // More buffers in open sections are no new bytes: taken.
        assert!(book.take(1, 64 * MB, || None).is_ok());
        book.give(1, a);
        book.give(1, a);
        // Room again: the third opens.
        assert_eq!(book.take(3, 64 * MB, || Some(3)).map(|t| t.0), Ok(3));
        assert_eq!(book.now(), (2, 128 * MB));
        // A cap of 0: nothing opens.
        let mut none: Book<u32> = Book::new(0);
        assert_eq!(none.take(1, 64 * MB, || Some(1)).map(|t| t.0), Err(Refused::Cap));
    }

    #[test]
    fn a_section_the_host_refuses_is_not_asked_again_and_gone_sections_are_forgotten() {
        let mut book: Book<u32> = Book::new(512 * MB);
        assert_eq!(book.take(5, 64 * MB, || None).map(|t| t.0), Err(Refused::Host));
        assert_eq!(book.take(5, 64 * MB, || panic!("asked again")).map(|t| t.0), Err(Refused::Host));
        assert_eq!(book.now(), (0, 0));
        // The runtime lets go of a section with a buffer still placed in it:
        // its bytes are no longer counted, and the handle given out again is
        // a section of its own.
        let (_, old, _) = book.take(6, 64 * MB, || Some(6)).unwrap();
        book.gone(6);
        book.gone(5);
        assert_eq!(book.now(), (0, 0));
        let (h, new, opened) = book.take(6, 32 * MB, || Some(7)).unwrap();
        assert!(opened && h == 7 && new != old);
        assert_eq!(book.give(6, old), None, "the old section's buffer");
        assert_eq!(book.now(), (1, 32 * MB));
        assert_eq!(book.take(5, 64 * MB, || Some(8)).map(|t| t.0), Ok(8));
    }

    #[test]
    fn a_closed_section_opens_when_the_pages_asked_fill_enough_of_it() {
        let mut book: Book<u32> = Book::new(512 * MB);
        let pages = |from: u64, n: u64| (from..from + n).map(|p| p << 16);
        // 1/16 of 64 MiB is 64 pages: 40 are not worth it, the same 40
        // asked again count once, 24 more are.
        assert!(!book.worth(1, 64 * MB, pages(0, 40), 16));
        assert!(!book.worth(1, 64 * MB, pages(0, 40), 16));
        assert!(book.worth(1, 64 * MB, pages(40, 24), 16));
        // Another section's asks are its own.
        assert!(!book.worth(2, 64 * MB, pages(0, 1), 16));
        // Open sections cost nothing more; a divisor of 0 asks no worth.
        book.take(1, 64 * MB, || Some(1)).unwrap();
        assert!(book.worth(1, 64 * MB, pages(0, 1), 16));
        assert!(book.worth(3, 64 * MB, pages(0, 1), 0));
        // Opened: what was wanted before is forgotten.
        book.give(1, 1);
        assert!(!book.worth(1, 64 * MB, pages(0, 1), 16));
    }

    #[test]
    fn the_counters_of_refusals_and_runs_do_not_overlap() {
        // (Run 548 counted the refusals at the cap as regions of one run.)
        assert!(S_REFUSED + REFUSED_NAMES.len() <= S_RUNS);
        assert!(S_RUNS + 4 <= S_SHADER && S_FLIGHT < S_SECTIONS && S_CLOSED_BYTES < S_TILED && S_TILED_BYTES < STATS.len());
        assert_eq!(Refused::Tiles as usize + 1, REFUSED_NAMES.len());
    }

    #[test]
    fn scattered_pages_are_tiles_of_one_window_not_a_copy() {
        // 20 runs, each page from another place of the section: more than a
        // buffer in one run could hold, but tile runs to a window.
        let base = 0x80_0000;
        let list: Vec<(usize, usize, usize, u64)> = (0..20).map(|k| (base + k * K, K, 3, (2 * k * K) as u64)).collect();
        let v = views(&list);
        let runs = runs_in(&v, base, base + 20 * K);
        assert_eq!(choose(&runs, base, base + 16, base + 16), Err(Refused::TooManyRuns));
        assert!(crate::tilemap::covers(&runs, base + 5, base + 20 * K));
        let tiles = crate::tilemap::tile_runs(&runs, base).unwrap();
        assert_eq!(tiles.len(), 20);
        assert_eq!((tiles[7].first, tiles[7].tiles, tiles[7].heap_tile), (7, 1, 14));
        // A hole in the ask leaves it a copy.
        let holey = runs_in(&views(&[(base, K, 3, 0), (base + 2 * K, K, 3, 4 * K as u64)]), base, base + 3 * K);
        assert!(!crate::tilemap::covers(&holey, base, base + 3 * K));
    }

    #[test]
    fn a_window_in_place_holds_a_copys_memory_whole() {
        let w = [(0x400000u64, 0x400000u64), (0x1000000, 0x200000)];
        assert!(span_holds(w.into_iter(), 0x500000, 0x600000, false));
        assert!(span_holds(w.into_iter(), 0x400000, 0x800000, true));
        // Part of it only, or a tail that would be read further.
        assert!(!span_holds(w.into_iter(), 0x700000, 0x900000, false));
        assert!(!span_holds(w.into_iter(), 0x500000, 0x700000, true));
        assert!(!span_holds(std::iter::empty(), 0, 1, false));
    }

    #[test]
    fn spans_join_and_answer() {
        let mut s = Spans::default();
        assert!(s.add(100, 200));
        assert!(!s.add(120, 180));
        assert!(s.add(300, 400));
        assert!(s.touches(150, 160) && s.touches(50, 101) && !s.touches(200, 300) && s.touches(399, 500));
        assert!(s.add(200, 300));
        assert!(s.covers(100, 400));
        assert_eq!(s.0.len(), 1);
        assert!(s.add(50, 60));
        assert!(!s.covers(50, 100));
        assert!(s.add(60, 100));
        assert_eq!(s.0.into_iter().collect::<Vec<_>>(), vec![(50, 400)]);
    }
}
