//! `VICTORY_RAM_CENSUS`: where the process's memory is, by owner, one line
//! every `VICTORY_RAM_CENSUS_S` seconds (5) and a line of peaks whenever
//! one rises, from a thread of its own.
//!
//! One walk of the address space (`VirtualQuery`) and one look at the
//! whole working set (`QueryWorkingSet`, every resident page with whether
//! it is shared) put every region in exactly one owner
//! ([`super::owners::Owner`]) with four columns: reserved, committed,
//! resident private, resident shared. The owners' columns add up to the
//! walk's totals by construction ([`account`]; the test checks it), and the
//! line sets the totals beside the system's own counters (working set,
//! private commit), so a gap between them is seen.
//!
//! The working set counts a page once per address it is mapped at: a page
//! of the title's physical-page sections that a title view, an alias and a
//! view of ours all show is three entries. Views whose section and offset
//! are known (the title's, [`crate::inplace`]; ours, noted in
//! [`super::owners`]) let the census count each such page once: "physical
//! once" is the working set less those repeats, and "only through runtime
//! views" the section pages no title view has in memory, which our views
//! alone hold there.
//!
//! Beside the owners: the PC's physical memory and commit, hard page faults
//! per second of the process and of the system, the card's own memory and
//! the PC's memory shared with it (DXGI), our own counters, and
//! what `VICTORY_RAM=2` and `VICTORY_RAM_GIVE` did ([`super::parked`], [`super::give`]). Every one of these has a
//! peak, said with the second and frame it was reached at.
//!
//! What it costs: the walk asks about every region (some 200,000, under a
//! second of this thread) and the working-set look copies one word per
//! resident page (16 MB for 8 GB); no lock of ours is held while either
//! runs (the books are copied first).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::Ordering;

use super::owners::{Known, OWNERS, Owner};

/// Console addresses lie below this.
const HOST: usize = 1 << 40;
const PAGE: u64 = 4096;
const MB: u64 = 1 << 20;

/// One region of the walk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Region {
    pub(crate) alloc: usize,
    pub(crate) at: usize,
    pub(crate) len: usize,
    pub(crate) state: u32,
    pub(crate) kind: u32,
    pub(crate) protect: u32,
}

/// A working-set entry as the census keeps it: the page's address, bit 0
/// set if the page is shared.
pub(crate) fn entry(va: usize, shared: bool) -> u64 {
    (va as u64 & !(PAGE - 1)) | u64::from(shared)
}

/// What the walk is told besides the regions: the noted ranges in address
/// order, the process heaps' first segments, and the files behind mapped
/// allocations at host addresses (by allocation base).
pub(crate) struct Facts<'a> {
    pub(crate) known: &'a [(usize, Known)],
    pub(crate) heaps: &'a HashSet<usize>,
    pub(crate) names: &'a HashMap<usize, String>,
    /// Buffers of ours inside allocations the heap made for them (blocks
    /// too large for its segments): address, bytes, owner. The allocation
    /// holding one, if it is about that size, is that owner's.
    pub(crate) inside: &'a [(usize, usize, Owner)],
}

/// One walk's books.
#[derive(Default, Clone, Debug, PartialEq)]
pub(crate) struct Table {
    /// By owner: reserved, committed, resident private, resident shared.
    pub(crate) rows: [[u64; 4]; OWNERS],
    /// Mapped files by name: allocations, committed, resident.
    pub(crate) files: BTreeMap<String, [u64; 3]>,
    /// Resident pages of known sections: working-set entries, distinct
    /// pages, distinct pages no title view holds, and of those the pages a
    /// view of the title's kept in the books alone shows (live title
    /// memory our view alone maps: it cannot be let go).
    pub(crate) section_pages: [u64; 4],
    /// Working-set entries, and those in no region of the walk.
    pub(crate) entries: u64,
    pub(crate) unplaced: u64,
    /// Committed private bytes (the walk's private commit).
    pub(crate) private_committed: u64,
    pub(crate) regions: u64,
    /// The largest allocations left to [`Owner::Other`]: committed and
    /// resident bytes, largest committed first (eight at most).
    pub(crate) other_top: Vec<(u64, u64)>,
}

impl Table {
    /// Bytes of the working set the owners hold.
    pub(crate) fn resident(&self) -> u64 {
        self.rows.iter().map(|r| r[2] + r[3]).sum()
    }

    /// The working set with every known section page counted once.
    pub(crate) fn once(&self) -> u64 {
        (self.entries - (self.section_pages[0] - self.section_pages[1])) * PAGE
    }
}

/// Whether a mapped file is a cache of compiled shaders or pipelines.
fn shader_cache(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["pipeline", "shader", "dxcache", "nv_cache", "glcache", "d3dscache", "\\nvidia\\"].iter().any(|k| n.contains(k))
}

/// The noted range holding `at`, if any.
fn known_at<'a>(known: &'a [(usize, Known)], at: usize) -> Option<(usize, &'a Known)> {
    let i = known.partition_point(|(k, _)| *k <= at);
    let (base, k) = known.get(i.checked_sub(1)?)?;
    (at < base + k.len).then_some((*base, k))
}

/// The owner of a region, and for a view of a known section the section
/// and the offset the region starts at.
fn owner_of(r: &Region, alloc: &AllocFacts, facts: &Facts) -> (Owner, Option<(usize, u64)>) {
    if let Some(owner) = alloc.inside {
        return (owner, None);
    }
    use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEM_MAPPED};
    // A noted allocation of ours is only its own allocation: one let go
    // whose addresses another took since is not it.
    if let Some((base, k)) = known_at(facts.known, r.at).filter(|(base, k)| k.section != 0 || r.alloc == *base) {
        let section = (k.section != 0).then(|| (k.section, k.offset + (r.at - base) as u64));
        return (k.owner, section);
    }
    let console = r.alloc < HOST;
    let owner = if r.kind == MEM_IMAGE {
        Owner::Images
    } else if r.kind == MEM_MAPPED {
        if console {
            Owner::TitleViews
        } else {
            match facts.names.get(&r.alloc) {
                Some(name) if shader_cache(name) => Owner::ShaderCaches,
                Some(_) => Owner::Files,
                None => Owner::Sections,
            }
        }
    } else if alloc.guard {
        // (Before the address: the system may put stacks low.)
        Owner::Stacks
    } else if alloc.write_combined {
        Owner::Driver
    } else if facts.heaps.contains(&r.alloc) || alloc.whole == 0xfd_0000 {
        // (Heap segments after the first are 15.8 MB allocations.)
        Owner::Heap
    } else if console {
        Owner::TitleMemory
    } else {
        Owner::Other
    };
    (owner, None)
}

#[derive(Default, Clone, Copy)]
struct AllocFacts {
    whole: usize,
    guard: bool,
    write_combined: bool,
    /// The owner of a buffer of ours this allocation is ([`Facts::inside`]).
    inside: Option<Owner>,
}

/// The books of one walk (pure, tested): `regions` in address order, `ws`
/// the working set's entries ([`entry`]) in order.
pub(crate) fn account(regions: &[Region], ws: &[u64], facts: &Facts) -> Table {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_PRIVATE, MEM_RESERVE, PAGE_GUARD, PAGE_WRITECOMBINE};
    let mut allocs: HashMap<usize, AllocFacts> = HashMap::new();
    for r in regions {
        let a = allocs.entry(r.alloc).or_default();
        a.whole += r.len;
        a.guard |= r.protect & PAGE_GUARD != 0;
        a.write_combined |= r.state == MEM_COMMIT && r.protect & PAGE_WRITECOMBINE != 0;
    }
    // Allocations that are a buffer of ours: private, at a host address,
    // not a heap segment, and no more than the buffer and two 64 KiB
    // granules of the heap's own around it.
    for &(at, len, owner) in facts.inside {
        let k = regions.partition_point(|r| r.at <= at);
        let Some(r) = k.checked_sub(1).map(|k| &regions[k]) else { continue };
        if at >= r.at + r.len || r.kind != MEM_PRIVATE || r.alloc < HOST || facts.heaps.contains(&r.alloc) {
            continue;
        }
        if let Some(a) = allocs.get_mut(&r.alloc)
            && a.whole != 0xfd_0000
            && a.whole <= len + (128 << 10)
        {
            a.inside = Some(owner);
        }
    }
    let mut other: HashMap<usize, (u64, u64)> = HashMap::new();
    let mut t = Table { regions: regions.len() as u64, entries: ws.len() as u64, ..Table::default() };
    // Section pages: (section, page index in it, how): resident through a
    // title view (0) or ours (1); shown by a title view with no mapping of
    // the host's, in the books alone (2, not resident there).
    let mut pages: Vec<(usize, u64, u8)> = Vec::new();
    let mut seen_files: HashSet<(usize, &str)> = HashSet::new();
    let mut i = 0;
    for r in regions {
        let (start, end) = (r.at as u64, (r.at + r.len) as u64);
        while i < ws.len() && ws[i] < start {
            t.unplaced += 1;
            i += 1;
        }
        let mut j = i;
        while j < ws.len() && ws[j] < end {
            j += 1;
        }
        let alloc = allocs.get(&r.alloc).copied().unwrap_or_default();
        let (owner, section) = owner_of(r, &alloc, facts);
        let row = &mut t.rows[owner as usize];
        if r.state == MEM_RESERVE {
            row[0] += r.len as u64;
        } else if r.state == MEM_COMMIT {
            row[1] += r.len as u64;
            if r.kind == MEM_PRIVATE {
                t.private_committed += r.len as u64;
            }
        }
        let (mut private, mut shared) = (0u64, 0u64);
        for &e in &ws[i..j] {
            if e & 1 == 0 {
                private += PAGE;
            } else {
                shared += PAGE;
            }
            if let Some((s, offset)) = section {
                let page = (offset + ((e & !(PAGE - 1)) - start)) / PAGE;
                pages.push((s, page, u8::from(owner == Owner::RuntimeViews)));
            }
        }
        if owner == Owner::TitleViews
            && r.state != MEM_COMMIT
            && let Some((s, offset)) = section
        {
            pages.extend((0..r.len as u64 / PAGE).map(|k| (s, offset / PAGE + k, 2)));
        }
        row[2] += private;
        row[3] += shared;
        if owner == Owner::Other {
            let o = other.entry(r.alloc).or_default();
            if r.state == MEM_COMMIT {
                o.0 += r.len as u64;
            }
            o.1 += private + shared;
        }
        if matches!(owner, Owner::Files | Owner::ShaderCaches)
            && let Some(name) = facts.names.get(&r.alloc)
        {
            let file = t.files.entry(name.clone()).or_default();
            if seen_files.insert((r.alloc, name.as_str())) {
                file[0] += 1;
            }
            if r.state == MEM_COMMIT {
                file[1] += r.len as u64;
            }
            file[2] += private + shared;
        }
        i = j;
    }
    t.unplaced += (ws.len() - i) as u64;
    let mut top: Vec<(u64, u64)> = other.into_values().collect();
    top.sort_unstable_by(|a, b| b.cmp(a));
    top.truncate(8);
    t.other_top = top;
    t.section_pages[0] = pages.iter().filter(|p| p.2 != 2).count() as u64;
    pages.sort_unstable();
    let mut k = 0;
    while k < pages.len() {
        let key = (pages[k].0, pages[k].1);
        let mut how = [false; 3];
        while k < pages.len() && (pages[k].0, pages[k].1) == key {
            how[pages[k].2 as usize] = true;
            k += 1;
        }
        if !how[0] && !how[1] {
            continue;
        }
        t.section_pages[1] += 1;
        if !how[0] {
            t.section_pages[2] += 1;
            t.section_pages[3] += u64::from(how[2]);
        }
    }
    t
}

/// Walks the address space.
fn walk() -> Vec<Region> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut regions: Vec<Region> = Vec::with_capacity(1 << 18);
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        if m.State != MEM_FREE {
            regions.push(Region {
                alloc: m.AllocationBase as usize,
                at: m.BaseAddress as usize,
                len: m.RegionSize,
                state: m.State,
                kind: m.Type,
                protect: m.Protect,
            });
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= at {
            break;
        }
        at = next;
    }
    regions
}

/// The whole working set, as sorted [`entry`]s; `buffer` is kept between
/// calls. `None` if the system says no.
fn working_set(buffer: &mut Vec<usize>) -> Option<Vec<u64>> {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSet;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const BAD_LENGTH: i32 = 24;
    if buffer.len() < 1 << 16 {
        buffer.resize(1 << 16, 0);
    }
    for _ in 0..6 {
        buffer[0] = 0;
        let bytes = u32::try_from(buffer.len() * size_of::<usize>()).ok()?;
        // SAFETY: our own process; a buffer of the size given, the count first.
        let ok = unsafe { K32QueryWorkingSet(GetCurrentProcess(), buffer.as_mut_ptr().cast(), bytes) } != 0;
        let n = buffer[0];
        if ok && n < buffer.len() {
            // Bit 8 shared, bits 12 and up the page.
            let mut out: Vec<u64> = buffer[1..=n].iter().map(|&e| entry(e, e >> 8 & 1 != 0)).collect();
            out.sort_unstable();
            return Some(out);
        }
        if !ok && std::io::Error::last_os_error().raw_os_error() != Some(BAD_LENGTH) {
            return None;
        }
        buffer.resize(n + n / 8 + (1 << 16), 0);
    }
    None
}

/// The process heaps' handles (their first segment's address).
fn heaps() -> HashSet<usize> {
    use windows_sys::Win32::System::Memory::GetProcessHeaps;
    let mut handles = vec![std::ptr::null_mut(); 256];
    // SAFETY: a buffer of the count given.
    let n = unsafe { GetProcessHeaps(handles.len() as u32, handles.as_mut_ptr()) } as usize;
    handles.iter().take(n.min(handles.len())).map(|&h| h as usize).collect()
}

/// The file behind the mapped allocation at `alloc`, if it is one.
fn mapped_name(alloc: usize) -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut name = [0u16; 520];
    // SAFETY: our own process; a buffer of the length given.
    let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), alloc as *const _, name.as_mut_ptr(), name.len() as u32) } as usize;
    (n > 0).then(|| String::from_utf16_lossy(&name[..n.min(name.len())]))
}

/// What the walk is told: ours noted, the title's views and our beside
/// views (`crate::inplace`), in address order.
fn known_now() -> Vec<(usize, Known)> {
    let mut known = super::owners::snapshot();
    let (title, whole) = crate::inplace::census_views();
    known.extend(title.into_iter().map(|(at, len, section, offset)| (at, Known { len, owner: Owner::TitleViews, section, offset })));
    known.extend(whole.into_iter().map(|(at, len, section)| (at, Known { len, owner: Owner::RuntimeViews, section, offset: 0 })));
    known.sort_by_key(|k| k.0);
    known.dedup_by_key(|k| k.0);
    known
}

/// Everything the line says besides the owners.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sample {
    /// The walk and the working-set look, in ms.
    pub(crate) ms: u64,
    pub(crate) level: u8,
    /// The process as the system counts it: working set, private commit.
    pub(crate) process: [u64; 2],
    /// The PC: physical, available, commit in use, commit limit.
    pub(crate) machine: [u64; 4],
    /// Hard faults per second: the process's, the system's; the process's
    /// private working set as the system counts it.
    pub(crate) hard: [u64; 2],
    pub(crate) private_ws: u64,
    /// The private commit of every process together.
    pub(crate) processes: u64,
    /// The card: own memory used, budget; the PC's shared with it used,
    /// budget.
    pub(crate) card: [u64; 4],
    /// Ours: CPU sides, windows, staging blocks, list scratch.
    pub(crate) ours: [u64; 4],
    /// `VICTORY_RAM_LAZY`: noted lazily, committed on touch or by calls,
    /// faults.
    pub(crate) lazy: [u64; 3],
    /// Views of title sections: the title's, ours.
    pub(crate) views: [u64; 2],
}

/// The census line (pure, tested).
pub(crate) fn line(t: &Table, s: &Sample, given: &str) -> String {
    let mb = |b: u64| b / MB;
    let rows: Vec<String> = Owner::ALL
        .iter()
        .filter(|&&o| t.rows[o as usize] != [0; 4])
        .map(|&o| {
            let r = t.rows[o as usize];
            format!("{} {}/{}/{}/{}", o.name(), mb(r[0]), mb(r[1]), mb(r[2]), mb(r[3]))
        })
        .collect();
    let mut files: Vec<(&String, &[u64; 3])> = t.files.iter().collect();
    files.sort_by(|a, b| b.1[2].cmp(&a.1[2]).then(a.0.cmp(b.0)));
    let files: Vec<String> = files
        .iter()
        .take(8)
        .map(|(name, f)| {
            let short = name.rsplit(['\\', '/']).next().unwrap_or(name);
            format!("{short} ({} views) {}/{}", f[0], mb(f[1]), mb(f[2]))
        })
        .collect();
    let reserved: u64 = t.rows.iter().map(|r| r[0]).sum();
    let committed: u64 = t.rows.iter().map(|r| r[1]).sum();
    let repeats = (t.section_pages[0] - t.section_pages[1]) * PAGE;
    format!(
        "memory census (VICTORY_RAM={} census, {} regions, {} resident pages, {} ms): working set {} MB by the walk ({} by the system), physical once {} MB \
({} MB of title section pages counted more than once, {} not in any region), private commit {} MB by the walk ({} by the system), private working set {} MB by the system, \
reserved {} MB, committed {} MB; owners reserved/committed/resident private/resident shared MB: {}; \
largest other private allocations committed/resident MB: {}; title section pages in memory {} MB once, {} MB of them only through runtime views ({} MB of those shown by views kept in the books alone); views of title sections: {} title, {} ours; files committed/resident MB: {}; \
PC: {} MB, available {} MB, commit {} of {} MB ({} left; every process's private commit {} MB, owned by no process {} MB); hard faults/s: process {}, system {}; card: own {} of {} MB, PC memory shared with it {} of {} MB; \
ours: CPU sides {} MB, windows {} MB, staging blocks {} MB, list scratch {} MB; lazy (VICTORY_RAM_LAZY): noted {} MB, committed since {} MB in {} faults; {}",
        s.level,
        t.regions,
        t.entries,
        s.ms,
        mb(t.resident()),
        mb(s.process[0]),
        mb(t.once()),
        mb(repeats),
        mb(t.unplaced * PAGE),
        mb(t.private_committed),
        mb(s.process[1]),
        mb(s.private_ws),
        mb(reserved),
        mb(committed),
        rows.join("; "),
        if t.other_top.is_empty() {
            "none".to_owned()
        } else {
            t.other_top.iter().map(|o| format!("{}/{}", mb(o.0), mb(o.1))).collect::<Vec<_>>().join(", ")
        },
        mb(t.section_pages[1] * PAGE),
        mb(t.section_pages[2] * PAGE),
        mb(t.section_pages[3] * PAGE),
        s.views[0],
        s.views[1],
        if files.is_empty() { "none".to_owned() } else { files.join("; ") },
        mb(s.machine[0]),
        mb(s.machine[1]),
        mb(s.machine[2]),
        mb(s.machine[3]),
        mb(s.machine[3].saturating_sub(s.machine[2])),
        mb(s.processes),
        mb(s.machine[2].saturating_sub(s.processes)),
        s.hard[0],
        s.hard[1],
        mb(s.card[0]),
        mb(s.card[1]),
        mb(s.card[2]),
        mb(s.card[3]),
        mb(s.ours[0]),
        mb(s.ours[1]),
        mb(s.ours[2]),
        mb(s.ours[3]),
        mb(s.lazy[0]),
        mb(s.lazy[1]),
        s.lazy[2],
        given,
    )
}

/// What the peak line follows: (name, higher is the peak; false: lower).
const PEAKS: [(&str, bool); 12] = [
    ("working set", true),
    ("physical once", true),
    ("private commit", true),
    ("PC in use", true),
    ("PC available (least)", false),
    ("hard faults/s of the process", true),
    ("hard faults/s of the system", true),
    ("card's own memory", true),
    ("PC memory shared with the card", true),
    ("runtime views only", true),
    ("PC commit in use", true),
    ("PC commit owned by no process", true),
];

/// Each peak: value, second and frame it was reached at.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Peaks {
    pub(crate) at: [(u64, u64, u64); 12],
    pub(crate) seen: bool,
}

impl Peaks {
    /// The values of one look, in [`PEAKS`]' order.
    pub(crate) fn values(t: &Table, s: &Sample) -> [u64; 12] {
        [
            t.resident(),
            t.once(),
            s.process[1],
            s.machine[0].saturating_sub(s.machine[1]),
            s.machine[1],
            s.hard[0],
            s.hard[1],
            s.card[0],
            s.card[2],
            t.section_pages[2] * PAGE,
            s.machine[2],
            if s.processes == 0 { 0 } else { s.machine[2].saturating_sub(s.processes) },
        ]
    }

    /// Takes one look's values; whether a peak moved.
    pub(crate) fn take(&mut self, values: [u64; 12], second: u64, frame: u64) -> bool {
        let mut moved = false;
        for (k, &v) in values.iter().enumerate() {
            let higher = PEAKS[k].1;
            let p = &mut self.at[k];
            if !self.seen || (higher && v > p.0) || (!higher && v < p.0) {
                moved |= self.seen;
                *p = (v, second, frame);
            }
        }
        self.seen = true;
        moved
    }

    /// The peak line (pure, tested).
    pub(crate) fn line(&self) -> String {
        let parts: Vec<String> = PEAKS
            .iter()
            .zip(self.at.iter())
            .map(|((name, _), &(v, second, frame))| {
                let value = if name.starts_with("hard") { format!("{v}") } else { format!("{} MB", v / MB) };
                format!("{name} {value} at {second} s (frame {frame})")
            })
            .collect();
        format!("memory peaks (VICTORY_RAM census): {}", parts.join("; "))
    }
}

/// Starts the census and give-back thread (once), if either is asked for.
pub(crate) fn start() {
    if !super::census_on() && !super::give_on() && !super::structural() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let seconds = std::env::var("VICTORY_RAM_CENSUS_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(5)
            .clamp(1, 3600);
        let spawned = std::thread::Builder::new().name("victory-ram-census".into()).spawn(move || run(seconds));
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the memory census");
        }
    });
}

fn run(seconds: u64) {
    let started = std::time::Instant::now();
    let mut ws_buffer: Vec<usize> = Vec::new();
    let mut nt_buffer: Vec<u8> = Vec::new();
    let mut names: HashMap<usize, String> = HashMap::new();
    let mut faults: Option<(std::time::Instant, [u64; 4])> = None;
    let mut peaks = Peaks::default();
    let mut peak_said = std::time::Instant::now();
    let mut give = super::give::Give::default();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(seconds));
        if super::give_on() {
            give.maybe_pass();
        }
        if super::structural() {
            crate::shadow::snapshot_decay();
            super::parked::pass();
        }
        if !super::census_on() {
            continue;
        }
        let began = std::time::Instant::now();
        let regions = walk();
        let Some(ws) = working_set(&mut ws_buffer) else {
            tracing::warn!("memory census: the working set could not be read");
            continue;
        };
        let known = known_now();
        let heaps = heaps();
        // The files behind mapped allocations at host addresses not ours.
        {
            use windows_sys::Win32::System::Memory::MEM_MAPPED;
            let allocs: HashSet<usize> = regions
                .iter()
                .filter(|r| r.kind == MEM_MAPPED && r.alloc >= HOST && known_at(&known, r.at).is_none())
                .map(|r| r.alloc)
                .collect();
            names.retain(|a, _| allocs.contains(a));
            for a in allocs {
                if !names.contains_key(&a)
                    && let Some(name) = mapped_name(a)
                {
                    names.insert(a, name);
                }
            }
        }
        let inside: Vec<(usize, usize, Owner)> =
            crate::shadow::snapshot_buffers().into_iter().map(|(at, len)| (at, len, Owner::Pools)).collect();
        let facts = Facts { known: &known, heaps: &heaps, names: &names, inside: &inside };
        let table = account(&regions, &ws, &facts);
        drop(regions);
        let ms = began.elapsed().as_millis() as u64;
        let process = super::sys::process();
        let now = std::time::Instant::now();
        let hard = super::sys::hard_faults(&mut nt_buffer).unwrap_or_default();
        let per_second = match faults {
            Some((then, before)) => {
                let s = now.duration_since(then).as_secs_f64().max(0.001);
                [0, 1].map(|k| (hard[k].saturating_sub(before[k]) as f64 / s) as u64)
            }
            None => [0, 0],
        };
        faults = Some((now, hard));
        let sample = Sample {
            ms,
            level: super::level(),
            process: [process[0], process[1]],
            machine: super::sys::machine(),
            hard: per_second,
            private_ws: hard[2],
            processes: hard[3],
            card: super::sys::card(),
            ours: [
                crate::shadow::PLAIN_BYTES[0].load(Ordering::Relaxed),
                crate::shadow::memory()[3],
                crate::pool::memory()[1] << 20,
                crate::host::ALIVE[2].load(Ordering::Relaxed),
            ],
            lazy: super::lazy::BOOKS.each_ref().map(|n| n.load(Ordering::Relaxed)),
            views: [
                known.iter().filter(|k| k.1.owner == Owner::TitleViews).count() as u64,
                known.iter().filter(|k| k.1.owner == Owner::RuntimeViews).count() as u64,
            ],
        };
        let parts = format!(
"{}; parked section pages (VICTORY_RAM=2): {}; snapshot pool {} MB, decay (VICTORY_RAM=2) {} passes gave back {} MB, snapshots made fresh since {} ({} MB); trims (VICTORY_RAM_GIVE): {}",
            super::sys::say_heaps(&super::sys::heaps()),
            super::parked::say(super::parked::counts()),
            crate::shadow::snapshot_pool_bytes() / MB,
            crate::shadow::SNAPSHOT_DECAY[0].load(Ordering::Relaxed),
            crate::shadow::SNAPSHOT_DECAY[1].load(Ordering::Relaxed) / MB,
            crate::shadow::SNAPSHOT_DECAY[2].load(Ordering::Relaxed),
            crate::shadow::SNAPSHOT_DECAY[3].load(Ordering::Relaxed) / MB,
            give.say()
        );
        tracing::info!("{}", line(&table, &sample, &parts));
        let moved = peaks.take(Peaks::values(&table, &sample), started.elapsed().as_secs(), crate::frame::current());
        if moved && peak_said.elapsed().as_secs() >= 30 {
            peak_said = std::time::Instant::now();
            tracing::info!("{}", peaks.line());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE, PAGE_WRITECOMBINE,
    };

    fn region(alloc: usize, at: usize, len: usize, state: u32, kind: u32, protect: u32) -> Region {
        Region { alloc, at, len, state, kind, protect }
    }

    const H: usize = 0x7ff0_0000_0000;

    /// Every region in one owner; the owners' columns add up to the walk's
    /// totals and to the working set.
    #[test]
    fn owners_add_up_to_the_totals() {
        let k = 64 << 10;
        let regions = vec![
            region(0x1000_0000, 0x1000_0000, 4 * k, MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE),
            region(0x1000_0000, 0x1004_0000, 12 * k, MEM_RESERVE, MEM_PRIVATE, 0),
            region(0x2000_0000, 0x2000_0000, k, MEM_COMMIT, MEM_MAPPED, PAGE_READWRITE),
            region(H, H, 2 * k, MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE | PAGE_WRITECOMBINE),
            region(H + 0x100_0000, H + 0x100_0000, k, MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE | PAGE_GUARD),
            region(H + 0x100_0000, H + 0x101_0000, k, MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE),
            region(H + 0x200_0000, H + 0x200_0000, k, MEM_COMMIT, MEM_IMAGE, PAGE_READWRITE),
            region(H + 0x300_0000, H + 0x300_0000, 3 * k, MEM_COMMIT, MEM_MAPPED, PAGE_READWRITE),
            region(H + 0x400_0000, H + 0x400_0000, k, MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE),
            region(H + 0x500_0000, H + 0x500_0000, k, MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE),
        ];
        let mut ws = vec![
            entry(0x1000_0000, false),
            entry(0x1000_1000, false),
            entry(0x2000_0000, true),
            entry(H, false),
            entry(H + 0x101_0000, false),
            entry(H + 0x200_0000, true),
            entry(H + 0x300_0000, true),
            entry(H + 0x400_0000, false),
            entry(H + 0x500_0000, false),
            entry(0x5000, false), // in no region
        ];
        ws.sort_unstable();
        let heaps: HashSet<usize> = [H + 0x400_0000].into_iter().collect();
        let names: HashMap<usize, String> = [(H + 0x300_0000, "\\Device\\HarddiskVolume3\\data\\big.pak".to_owned())].into_iter().collect();
        let t = account(&regions, &ws, &Facts { known: &[], heaps: &heaps, names: &names, inside: &[] });
        let row = |o: Owner| t.rows[o as usize];
        assert_eq!(row(Owner::TitleMemory), [12 * k as u64, 4 * k as u64, 2 * PAGE, 0]);
        assert_eq!(row(Owner::TitleViews), [0, k as u64, 0, PAGE]);
        assert_eq!(row(Owner::Driver), [0, 2 * k as u64, PAGE, 0]);
        assert_eq!(row(Owner::Stacks), [0, 2 * k as u64, PAGE, 0]);
        assert_eq!(row(Owner::Images), [0, k as u64, 0, PAGE]);
        assert_eq!(row(Owner::Files), [0, 3 * k as u64, 0, PAGE]);
        assert_eq!(row(Owner::Heap), [0, k as u64, PAGE, 0]);
        assert_eq!(row(Owner::Other), [0, k as u64, PAGE, 0]);
        assert_eq!(t.files["\\Device\\HarddiskVolume3\\data\\big.pak"], [1, 3 * k as u64, PAGE]);
        assert_eq!(t.unplaced, 1);
        // Totals.
        let walked: u64 = regions.iter().map(|r| r.len as u64).sum();
        assert_eq!(t.rows.iter().map(|r| r[0] + r[1]).sum::<u64>(), walked);
        assert_eq!(t.resident() / PAGE + t.unplaced, ws.len() as u64);
        let private: u64 = regions.iter().filter(|r| r.kind == MEM_PRIVATE && r.state == MEM_COMMIT).map(|r| r.len as u64).sum();
        assert_eq!(t.private_committed, private);
    }

    /// A page of a section that a title view and one of ours both show is
    /// two working-set entries and one physical page.
    #[test]
    fn a_doubly_mapped_section_page_counts_once() {
        let k = 64 << 10;
        let (title, soft, ours) = (0x3000_0000usize, 0x4000_0000usize, H + 0x800_0000);
        let regions = vec![
            region(title, title, k, MEM_COMMIT, MEM_MAPPED, PAGE_READWRITE),
            region(soft, soft, k, MEM_RESERVE, MEM_PRIVATE, 0),
            region(ours, ours, 4 * k, MEM_COMMIT, MEM_MAPPED, PAGE_READWRITE),
        ];
        // The title's view shows the section's second 64 KiB page; one in
        // the books alone (a placeholder) its fourth.
        let known = vec![
            (title, Known { len: k, owner: Owner::TitleViews, section: 9, offset: k as u64 }),
            (soft, Known { len: k, owner: Owner::TitleViews, section: 9, offset: 3 * k as u64 }),
            (ours, Known { len: 4 * k, owner: Owner::RuntimeViews, section: 9, offset: 0 }),
        ];
        let mut ws = vec![
            entry(title, true),            // section page 16
            entry(title + 0x1000, true),   // 17
            entry(ours + k, true),         // 16 again
            entry(ours + 3 * k, true),     // 48: ours alone, shown in the books
        ];
        ws.sort_unstable();
        let t = account(&regions, &ws, &Facts { known: &known, heaps: &HashSet::new(), names: &HashMap::new(), inside: &[] });
        assert_eq!(t.section_pages, [4, 3, 1, 1]);
        assert_eq!(t.resident(), 4 * PAGE);
        assert_eq!(t.once(), 3 * PAGE);
        assert_eq!(t.rows[Owner::RuntimeViews as usize][3], 2 * PAGE);
    }

    /// The real thing: a section mapped twice and touched through both
    /// views is two working-set entries a page and counted once.
    #[test]
    fn a_walk_of_this_process_counts_a_doubly_mapped_section_once() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, UnmapViewOfFile};
        use windows_sys::Win32::Foundation::CloseHandle;
        const LEN: usize = 1 << 20;
        // SAFETY: a section of our own, mapped twice, touched, let go.
        let (section, one, two) = unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, LEN as u32, std::ptr::null());
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as usize;
            assert!(one != 0 && two != 0);
            std::ptr::write_bytes(one as *mut u8, 1, LEN);
            for p in (0..LEN).step_by(4096) {
                std::ptr::read_volatile((two + p) as *const u8);
            }
            (section, one, two)
        };
        let known = vec![
            (one.min(two), Known { len: LEN, owner: if one < two { Owner::TitleViews } else { Owner::RuntimeViews }, section: section as usize, offset: 0 }),
            (one.max(two), Known { len: LEN, owner: if one < two { Owner::RuntimeViews } else { Owner::TitleViews }, section: section as usize, offset: 0 }),
        ];
        let regions = walk();
        let ws = working_set(&mut Vec::new()).expect("the working set");
        // Only the two views' regions: the rest of the process moves.
        let ours: Vec<Region> = regions.into_iter().filter(|r| (r.at >= one && r.at < one + LEN) || (r.at >= two && r.at < two + LEN)).collect();
        let t = account(&ours, &ws, &Facts { known: &known, heaps: &HashSet::new(), names: &HashMap::new(), inside: &[] });
        let pages = (LEN as u64) / PAGE;
        // Both views hold every page (the system may have trimmed a few).
        assert!(t.section_pages[0] >= 2 * pages - 8, "{:?}", t.section_pages);
        assert!(t.section_pages[1] <= pages && t.section_pages[1] >= pages - 4, "{:?}", t.section_pages);
        assert_eq!(t.section_pages[2], 0, "the title's view holds them all");
        // SAFETY: our views and section.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ });
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: two as *mut _ });
            CloseHandle(section);
        }
    }

    #[test]
    fn the_whole_process_adds_up() {
        let regions = walk();
        let ws = working_set(&mut Vec::new()).expect("the working set");
        let t = account(&regions, &ws, &Facts { known: &[], heaps: &heaps(), names: &HashMap::new(), inside: &[] });
        let walked: u64 = regions.iter().map(|r| r.len as u64).sum();
        assert_eq!(t.rows.iter().map(|r| r[0] + r[1]).sum::<u64>(), walked);
        assert_eq!(t.resident() / PAGE + t.unplaced, ws.len() as u64);
        assert!(t.rows[Owner::Images as usize][1] > 0, "programs are images");
        assert!(t.rows[Owner::Stacks as usize][1] > 0, "threads have stacks");
        // Within a few MB of what the system counts (the process moves).
        // (Other tests allocate and free while this one walks: the two
        // counts are taken again, a few times, before they are called apart.)
        let mut apart = (t.resident() as i64 - super::super::sys::process()[0] as i64).unsigned_abs();
        for _ in 0..5 {
            if apart < 64 * MB {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
            let regions = walk();
            let ws = working_set(&mut Vec::new()).expect("the working set");
            let t = account(&regions, &ws, &Facts { known: &[], heaps: &heaps(), names: &HashMap::new(), inside: &[] });
            apart = (t.resident() as i64 - super::super::sys::process()[0] as i64).unsigned_abs();
        }
        assert!(apart < 64 * MB, "{apart} bytes apart");
    }

    #[test]
    fn the_lines_say_owners_and_peaks() {
        let mut t = Table { entries: 10, section_pages: [6, 4, 1, 0], regions: 3, ..Table::default() };
        t.rows[Owner::TitleMemory as usize] = [3 * MB, 2 * MB, MB, 0];
        t.files.insert("C:\\x\\a.bin".into(), [2, 5 * MB, 3 * MB]);
        let s = Sample { level: 2, process: [7 * MB, 9 * MB], hard: [12, 340], machine: [16 << 30, 2 << 30, 26 << 30, 37 << 30], processes: 9 << 30, ..Sample::default() };
        let text = line(&t, &s, "nothing");
        assert!(text.contains("title memory 3/2/1/0"), "{text}");
        assert!(text.contains("a.bin (2 views) 5/3"), "{text}");
        assert!(text.contains("hard faults/s: process 12, system 340"), "{text}");
        assert!(text.contains("VICTORY_RAM=2"), "{text}");
        assert!(text.contains("commit 26624 of 37888 MB (11264 left; every process's private commit 9216 MB, owned by no process 17408 MB)"), "{text}");
        let mut p = Peaks::default();
        assert!(!p.take(Peaks::values(&t, &s), 1, 10));
        let mut s2 = s;
        s2.hard = [50, 100];
        s2.machine[1] = 1 << 30;
        assert!(p.take(Peaks::values(&t, &s2), 9, 90));
        let text = p.line();
        assert!(text.contains("hard faults/s of the process 50 at 9 s (frame 90)"), "{text}");
        assert!(text.contains("hard faults/s of the system 340 at 1 s (frame 10)"), "{text}");
        assert!(text.contains("PC available (least) 1024 MB at 9 s"), "{text}");
    }
}
