//! Who touches GPU-resident pieces (`VICTORY_GPU_RESIDENT_WHO=1`, off by
//! default; only with `VICTORY_GPU_RESIDENT`; read once).
//!
//! RUNTIME SWITCH `VICTORY_GPU_RESIDENT_WHO`: `1` turns the census on;
//! anything else (or unset) leaves every path as before. A diagnostic: it
//! says whether the title's CPU really reads what shaders wrote in a block,
//! or only touches its own bytes beside them (false sharing of a 64 KiB
//! block), and from which instruction.
//!
//! For each access that brings an owned piece down it notes:
//! - where from: the faulting instruction's address (`ExceptionAddress`),
//!   shown at report time as an offset in the title's image (`title+0x..`),
//!   in another module (`name.dll+0x..`), `runtime+0x..` for our own
//!   executable; a runtime read that asked for the fetch is named by the
//!   source line that asked (`runtime host.rs:123`);
//! - read or write, the address, the size of the access (decoded from the
//!   instruction's bytes for the common moves and arithmetic; `?` else;
//!   for a runtime read the range it asked for), the offset in the block;
//! - what was touched: dwords the card wrote (they differ between the card's
//!   side and the CPU side when the piece is fetched, before its merge: all
//!   the shader writes since the block was taken), only the same 4 KiB page
//!   as such dwords, or neither (a neighbour's bytes), or unknown (the
//!   piece was not fetched by a merge that could tell).
//!
//! Every ~10 s a report gives the 40 origins with the most accesses and the
//! totals, counted since the start of the run.
//!
//! With the census on, pieces refused for "several views" and "guarded
//! view" are taken too (more samples): see [`super::gpu_owned`] for how
//! the other views are guarded and why that is safe.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const BLOCK: usize = crate::watch::BLOCK;

/// Whether the census is on (`VICTORY_GPU_RESIDENT_WHO=1` with the rule).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_GPU_RESIDENT_WHO").is_some_and(|v| v == "1");
        let on = asked && super::gpu_owned::enabled();
        if on {
            tracing::info!("GPU-resident census on (VICTORY_GPU_RESIDENT_WHO=1)");
        } else if asked {
            tracing::warn!("VICTORY_GPU_RESIDENT_WHO=1 needs VICTORY_GPU_RESIDENT: no census");
        }
        on
    })
}

/// Where an access came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Origin {
    /// An instruction at this address faulted.
    Code(usize),
    /// A runtime read asked for the fetch at this source line.
    Runtime(&'static str, u32),
}

/// What an access touched of a block the card wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Touch {
    /// Dwords the card wrote.
    GpuDwords = 0,
    /// Not those dwords, but a 4 KiB page that holds some.
    GpuPage = 1,
    /// Neither: the title's (or another user's) bytes beside the card's.
    Neighbour = 2,
    /// Not known: no merge told which bytes the card wrote.
    Unknown = 3,
}

/// `[at, at + len)` against the card's written runs of its block (title
/// addresses, in order). `None`: not known.
pub(crate) fn classify(runs: Option<&[(usize, usize)]>, at: usize, len: usize) -> Touch {
    let Some(runs) = runs else {
        return Touch::Unknown;
    };
    let end = at.saturating_add(len.max(1));
    let meets = |from: usize, to: usize| runs.iter().any(|&(a, b)| a < to && from < b);
    if meets(at, end) {
        return Touch::GpuDwords;
    }
    let (p0, p1) = (at & !(4096 - 1), (end - 1) / 4096 * 4096 + 4096);
    if meets(p0, p1) { Touch::GpuPage } else { Touch::Neighbour }
}

/// The dwords in which `gpu` (the card's side) and `held` (the CPU side)
/// differ, as joined title ranges, for bytes at title address `title`.
pub(crate) fn written_runs(title: usize, gpu: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    let n = gpu.len().min(held.len());
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        let e = (i + 4).min(n);
        if gpu[i..e] != held[i..e] {
            match out.last_mut() {
                Some(last) if last.1 == title + i => last.1 = title + e,
                _ => out.push((title + i, title + e)),
            }
        }
        i = e;
    }
    out
}

/// One origin's accesses.
#[derive(Clone, Debug, Default)]
pub(crate) struct Row {
    pub(crate) count: u64,
    pub(crate) reads: u64,
    pub(crate) writes: u64,
    pub(crate) blocks: HashSet<usize>,
    /// By [`Touch`].
    pub(crate) touch: [u64; 4],
    /// Sizes seen (bytes; 0: not decoded), at most a few.
    pub(crate) sizes: Vec<usize>,
    /// The last access: address, offset in its block.
    pub(crate) last: (usize, usize),
    /// Bytes of the accesses, by [`Touch`] (size 0, not decoded: counted as 4).
    pub(crate) bytes: [u64; 4],
    /// Bytes of the pieces brought down from the card for this origin's reads.
    pub(crate) fetched: u64,
}

/// The census: rows by origin and the totals by [`Touch`].
#[derive(Debug, Default)]
pub(crate) struct Tally {
    rows: HashMap<Origin, Row>,
    total: [u64; 4],
}

impl Tally {
    /// One access: from `origin`, a write or a read of `len` bytes at `at`
    /// (`len` 0: size not known), which touched `touch`.
    pub(crate) fn note(&mut self, origin: Origin, write: bool, at: usize, len: usize, touch: Touch) {
        let row = self.rows.entry(origin).or_default();
        row.count += 1;
        if write {
            row.writes += 1;
        } else {
            row.reads += 1;
        }
        row.blocks.insert(at / BLOCK);
        row.touch[touch as usize] += 1;
        if !row.sizes.contains(&len) && row.sizes.len() < 4 {
            row.sizes.push(len);
        }
        row.last = (at, at % BLOCK);
        row.bytes[touch as usize] += len.max(4) as u64;
        self.total[touch as usize] += 1;
    }

    /// The `n` origins with the most accesses, most first (ties by origin,
    /// so the order is stable).
    pub(crate) fn top(&self, n: usize) -> Vec<(Origin, &Row)> {
        let mut rows: Vec<(Origin, &Row)> = self.rows.iter().map(|(o, r)| (*o, r)).collect();
        rows.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| format!("{:?}", a.0).cmp(&format!("{:?}", b.0))));
        rows.truncate(n);
        rows
    }

    pub(crate) fn total(&self) -> [u64; 4] {
        self.total
    }

    pub(crate) fn origins(&self) -> usize {
        self.rows.len()
    }

    /// A piece of `bytes` brought down for a read of `origin`.
    pub(crate) fn fetched(&mut self, origin: Origin, bytes: usize) {
        self.rows.entry(origin).or_default().fetched += bytes as u64;
    }

    /// Bytes by kind (the runtime's reads, the title's reads, the title's writes), each by
    /// [`Touch`]. An instruction seen both reading and writing counts as a read.
    pub(crate) fn bytes_by_kind(&self) -> [[u64; 4]; 3] {
        let mut out = [[0; 4]; 3];
        for (origin, row) in &self.rows {
            let k = match origin {
                Origin::Runtime(..) => 0,
                Origin::Code(_) if row.reads == 0 => 2,
                Origin::Code(_) => 1,
            };
            for t in 0..4 {
                out[k][t] += row.bytes[t];
            }
        }
        out
    }

    pub(crate) fn fetched_total(&self) -> u64 {
        self.rows.values().map(|r| r.fetched).sum()
    }
}

/// A loaded module: base, bytes, file name.
#[derive(Clone, Debug)]
pub(crate) struct Module {
    pub(crate) base: usize,
    pub(crate) size: usize,
    pub(crate) name: String,
}

/// `rip` as the report shows it: `title+0x..` in the title's image (an
/// executable that is not ours), `runtime+0x..` in our own executable
/// (`own`), `name+0x..` in another module, `?0x..` in none.
pub(crate) fn label(rip: usize, modules: &[Module], own: usize) -> String {
    let Some(m) = modules.iter().find(|m| m.base <= rip && rip < m.base.saturating_add(m.size)) else {
        return format!("?{rip:#x}");
    };
    let off = rip - m.base;
    if m.base == own {
        format!("runtime+{off:#x}")
    } else if m.name.to_ascii_lowercase().ends_with(".exe") {
        format!("title+{off:#x}")
    } else {
        format!("{}+{off:#x}", m.name)
    }
}

/// The modules of this process and our own executable's base.
fn modules() -> (Vec<Module>, usize) {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::ProcessStatus::{EnumProcessModules, GetModuleBaseNameW, GetModuleInformation, MODULEINFO};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut out = Vec::new();
    // SAFETY: plain queries of this process into buffers of ours.
    unsafe {
        let process = GetCurrentProcess();
        let own = GetModuleHandleW(std::ptr::null()) as usize;
        let mut handles = vec![std::ptr::null_mut(); 1024];
        let mut needed = 0u32;
        if EnumProcessModules(process, handles.as_mut_ptr(), (handles.len() * size_of::<usize>()) as u32, &mut needed) == 0 {
            return (out, own);
        }
        handles.truncate((needed as usize / size_of::<usize>()).min(handles.len()));
        for h in handles {
            let mut info: MODULEINFO = std::mem::zeroed();
            if GetModuleInformation(process, h, &mut info, size_of::<MODULEINFO>() as u32) == 0 {
                continue;
            }
            let mut name = [0u16; 260];
            let n = GetModuleBaseNameW(process, h, name.as_mut_ptr(), name.len() as u32) as usize;
            out.push(Module {
                base: info.lpBaseOfDll as usize,
                size: info.SizeOfImage as usize,
                name: String::from_utf16_lossy(&name[..n]),
            });
        }
        (out, own)
    }
}

/// The bytes of the instruction at `rip`, as many of 15 as its region
/// holds (code that just ran: committed and readable).
pub(crate) fn code_at(rip: usize) -> Vec<u8> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: an address and an out pointer of the right size.
    let n = unsafe { VirtualQuery(rip as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State != MEM_COMMIT || info.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 {
        return Vec::new();
    }
    let end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    let len = end.saturating_sub(rip).min(15);
    // SAFETY: inside one committed, accessible region (checked above).
    unsafe { std::slice::from_raw_parts(rip as *const u8, len) }.to_vec()
}

/// The size in bytes of the memory operand of the x86-64 instruction in
/// `code`, for the common moves, arithmetic and SSE/AVX loads and stores;
/// `None` when not known (x87, EVEX, the rest). Element size for string
/// instructions (a `rep` prefix repeats it).
pub(crate) fn access_size(code: &[u8]) -> Option<usize> {
    let mut i = 0;
    let mut opsize16 = false;
    let mut rep = 0u8;
    while i < code.len().min(14) {
        match code[i] {
            0x66 => opsize16 = true,
            0xF2 | 0xF3 => rep = code[i],
            0xF0 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 | 0x67 => {}
            _ => break,
        }
        i += 1;
    }
    let mut rex_w = false;
    if let Some(&b) = code.get(i)
        && (0x40..=0x4F).contains(&b)
    {
        rex_w = b & 8 != 0;
        i += 1;
    }
    let op = *code.get(i)?;
    let full = if rex_w { 8 } else if opsize16 { 2 } else { 4 };
    match op {
        0xC5 | 0xC4 => vex_size(&code[i..]),
        0x0F => {
            let op2 = *code.get(i + 1)?;
            let simd = |plain: usize| match (opsize16, rep) {
                (_, 0xF3) => 4,
                (_, 0xF2) => 8,
                (true, _) => 16,
                _ => plain,
            };
            Some(match op2 {
                0x10 | 0x11 | 0x51 | 0x58 | 0x59 | 0x5C | 0x5D | 0x5E | 0x5F => simd(16),
                0x12 | 0x13 | 0x16 | 0x17 | 0xD6 => 8,
                0x28 | 0x29 | 0x2B => 16,
                0x2E | 0x2F => {
                    if opsize16 {
                        8
                    } else {
                        4
                    }
                }
                0x6F | 0x7F => {
                    if opsize16 || rep == 0xF3 {
                        16
                    } else {
                        8
                    }
                }
                0x6E | 0x7E if rep == 0xF3 => 8,
                0x6E | 0x7E => {
                    if rex_w {
                        8
                    } else {
                        4
                    }
                }
                0xE7 => {
                    if opsize16 {
                        16
                    } else {
                        8
                    }
                }
                0xB6 | 0xBE | 0xB0 | 0xC0 => 1,
                0xB7 | 0xBF => 2,
                0xB1 | 0xC1 | 0xC3 | 0x40..=0x4F | 0xAF => full,
                0xC7 => {
                    if rex_w {
                        16
                    } else {
                        8
                    }
                }
                0x60..=0x6D | 0x74..=0x76 | 0xD1..=0xD5 | 0xD8..=0xDF | 0xE0..=0xE5 | 0xE8..=0xEF | 0xF1..=0xFE => {
                    if opsize16 {
                        16
                    } else {
                        8
                    }
                }
                _ => return None,
            })
        }
        0x00 | 0x02 | 0x08 | 0x0A | 0x10 | 0x12 | 0x18 | 0x1A | 0x20 | 0x22 | 0x28 | 0x2A | 0x30 | 0x32 | 0x38 | 0x3A
        | 0x80 | 0x84 | 0x86 | 0x88 | 0x8A | 0xC0 | 0xC6 | 0xD0 | 0xD2 | 0xF6 | 0xFE | 0xA4 | 0xA6 | 0xAA | 0xAC
        | 0xAE => Some(1),
        0x01 | 0x03 | 0x09 | 0x0B | 0x11 | 0x13 | 0x19 | 0x1B | 0x21 | 0x23 | 0x29 | 0x2B | 0x31 | 0x33 | 0x39 | 0x3B
        | 0x81 | 0x83 | 0x85 | 0x87 | 0x89 | 0x8B | 0xC1 | 0xC7 | 0xD1 | 0xD3 | 0xF7 | 0xA5 | 0xA7 | 0xAB | 0xAD
        | 0xAF => Some(full),
        0x63 => Some(4),
        0x8F => Some(8),
        _ => None,
    }
}

/// [`access_size`] of a VEX-encoded instruction (`code` begins at C4/C5).
fn vex_size(code: &[u8]) -> Option<usize> {
    let (map, w, l, pp, op) = match code.first()? {
        0xC5 => {
            let b = *code.get(1)?;
            (1u8, false, b & 4 != 0, b & 3, *code.get(2)?)
        }
        _ => {
            let b1 = *code.get(1)?;
            let b2 = *code.get(2)?;
            (b1 & 0x1F, b2 & 0x80 != 0, b2 & 4 != 0, b2 & 3, *code.get(3)?)
        }
    };
    let vector = if l { 32 } else { 16 };
    Some(match (map, op) {
        (1, 0x10 | 0x11) if pp == 2 => 4,
        (1, 0x10 | 0x11) if pp == 3 => 8,
        (1, 0x12 | 0x13 | 0x16 | 0x17 | 0xD6) => 8,
        (1, 0x6E | 0x7E) if pp == 2 => 8,
        (1, 0x6E | 0x7E) => {
            if w {
                8
            } else {
                4
            }
        }
        (2, 0x18) => 4,
        (2, 0x19) => 8,
        (2, 0x5A) => 16,
        (1..=3, _) => vector,
        _ => return None,
    })
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);
/// The card's written runs of fetched owned blocks, by block, as their
/// merge found them (kept for the faults that come after the fetch).
static WRITTEN: Mutex<Option<HashMap<usize, Vec<(usize, usize)>>>> = Mutex::new(None);
static ACCESSES: AtomicU64 = AtomicU64::new(0);
/// Bytes of owned pieces merged down by a merge that could tell, and of them the bytes the
/// card had written (the written runs); from the first such merge on.
static MERGED: AtomicU64 = AtomicU64::new(0);
static CARD_WRITTEN: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<std::time::Instant> = OnceLock::new();

fn note(origin: Origin, write: bool, at: usize, len: usize) {
    let block = at / BLOCK;
    let touch = {
        let written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        classify(written.as_ref().and_then(|w| w.get(&block)).map(Vec::as_slice), at, len)
    };
    TALLY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Tally::default).note(origin, write, at, len, touch);
    ACCESSES.fetch_add(1, Ordering::Relaxed);
}

/// An owned piece of `shadow` at offset `lo` (title address `title`) is
/// about to be merged with the card's bytes `gpu`: what differs from its
/// CPU side is what the shaders wrote since it was taken.
pub(crate) fn merging(shadow: &crate::shadow::Shadow, lo: usize, title: usize, gpu: &[u8]) {
    let Some(held) = shadow.cpu_side_bytes(lo, gpu.len()) else {
        return;
    };
    let runs = written_runs(title, gpu, &held);
    START.get_or_init(std::time::Instant::now);
    MERGED.fetch_add(gpu.len() as u64, Ordering::Relaxed);
    CARD_WRITTEN.fetch_add(runs.iter().map(|&(a, e)| (e - a) as u64).sum(), Ordering::Relaxed);
    let mut written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    let map = written.get_or_insert_with(HashMap::new);
    let block = title / BLOCK;
    // (A piece is one block; the part of a block a copy holds, too.)
    map.entry(block).or_default().extend(runs);
    if let Some(r) = map.get_mut(&block) {
        r.sort_unstable();
    }
}

/// A title fault at `at` by the instruction at `rip` (`write`: a store),
/// after its piece was fetched. `code`: the instruction's bytes.
pub(crate) fn title_fault(rip: usize, code: &[u8], at: usize, write: bool) {
    note(Origin::Code(rip), write, at, access_size(code).unwrap_or(0));
}

/// A runtime read of `[at, at + len)` that fetched an owned piece, asked
/// for at `caller`; `piece` is the title range of the piece.
pub(crate) fn runtime(caller: &'static std::panic::Location<'static>, at: usize, len: usize, piece: (usize, usize)) {
    // What of the read lies in the piece's block.
    let block = (piece.0 / BLOCK * BLOCK, piece.0 / BLOCK * BLOCK + BLOCK);
    let (a, e) = (at.max(block.0), at.saturating_add(len).min(block.1));
    let (a, n) = if a < e { (a, e - a) } else { (piece.0, piece.1 - piece.0) };
    let file = caller.file().rsplit(['/', '\\']).next().unwrap_or(caller.file());
    let origin = Origin::Runtime(file, caller.line());
    note(origin, false, a, n);
    TALLY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Tally::default).fetched(origin, piece.1 - piece.0);
}

/// Freed or remapped memory: what was known of its blocks goes.
pub(crate) fn forget(at: usize, len: usize) {
    let mut written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = written.as_mut()
        && !map.is_empty()
    {
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        if last - first < map.len() {
            for b in first..last {
                map.remove(&b);
            }
        } else {
            map.retain(|&b, _| b < first || b >= last);
        }
    }
}

/// The report, every ~10 s while the census is on.
pub(crate) fn log() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if !on() {
        return;
    }
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        if last.is_some_and(|t| now.duration_since(t).as_secs() < 10) {
            return;
        }
        *last = Some(now);
    }
    let (top, total, origins) = {
        let tally = TALLY.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tally) = tally.as_ref() else {
            tracing::info!("GPU-resident census (VICTORY_GPU_RESIDENT_WHO=1): no access to an owned piece yet");
            return;
        };
        let top: Vec<(Origin, Row)> = tally.top(40).into_iter().map(|(o, r)| (o, r.clone())).collect();
        let kinds = tally.bytes_by_kind();
        let secs = START.get().map_or(0.0, |t| t.elapsed().as_secs_f64()).max(1e-3);
        let mb = |b: u64| b as f64 / secs / 1e6;
        for (k, name) in ["the runtime's reads", "the title's reads", "the title's writes"].iter().enumerate() {
            tracing::info!(
                "GPU-resident census, MB per second over {:.0} s, {}: {:.3} on dwords the card wrote, {:.3} on their \
                 page only, {:.3} on neighbours' bytes, {:.3} not known",
                secs,
                name,
                mb(kinds[k][0]),
                mb(kinds[k][1]),
                mb(kinds[k][2]),
                mb(kinds[k][3]),
            );
        }
        tracing::info!(
            "GPU-resident census, MB per second: {:.2} of owned pieces merged down ({:.2} the card had written in \
             them), {:.2} of pieces fetched for the runtime's own reads",
            mb(MERGED.load(Ordering::Relaxed)),
            mb(CARD_WRITTEN.load(Ordering::Relaxed)),
            mb(tally.fetched_total()),
        );
        (top, tally.total(), tally.origins())
    };
    let (modules, own) = modules();
    let all: u64 = total.iter().sum();
    tracing::info!(
        "GPU-resident census (VICTORY_GPU_RESIDENT_WHO=1), since the start: {} accesses from {} origins; on dwords the \
         card wrote {}, on their 4 KiB page only {}, on neighbours' bytes {} (false sharing), not known {}",
        all,
        origins,
        total[0],
        total[1],
        total[2],
        total[3],
    );
    for (rank, (origin, row)) in top.iter().enumerate() {
        let from = match origin {
            Origin::Code(rip) => label(*rip, &modules, own),
            Origin::Runtime(file, line) => format!("runtime {file}:{line}"),
        };
        let sizes: Vec<String> = row.sizes.iter().map(|&s| if s == 0 { "?".into() } else { s.to_string() }).collect();
        tracing::info!(
            "GPU-resident census #{}: {} {} accesses ({} reads, {} writes) in {} blocks, sizes {}; card's dwords {}, \
             their page {}, neighbours {}, not known {}; last at {:#x} (block offset {:#x}); bytes by the same \
             classes {}/{}/{}/{}; pieces fetched for it {} bytes",
            rank + 1,
            from,
            row.count,
            row.reads,
            row.writes,
            row.blocks.len(),
            sizes.join("/"),
            row.touch[0],
            row.touch[1],
            row.touch[2],
            row.touch[3],
            row.last.0,
            row.last.1,
            row.bytes[0],
            row.bytes[1],
            row.bytes[2],
            row.bytes[3],
            row.fetched,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, Module, Origin, Tally, Touch, access_size, classify, label, written_runs};

    #[test]
    fn instruction_addresses_become_image_offsets() {
        let modules = vec![
            Module { base: 0x1_4000_0000, size: 0x10_0000, name: "Title.EXE".into() },
            Module { base: 0x7ff6_0000_0000, size: 0x20_0000, name: "victory.exe".into() },
            Module { base: 0x7ffa_0000_0000, size: 0x1_0000, name: "ntdll.dll".into() },
        ];
        let own = 0x7ff6_0000_0000;
        assert_eq!(label(0x1_4000_1234, &modules, own), "title+0x1234");
        assert_eq!(label(0x1_4000_0000, &modules, own), "title+0x0");
        assert_eq!(label(0x1_400f_ffff, &modules, own), "title+0xfffff");
        assert_eq!(label(0x1_4010_0000, &modules, own), "?0x140100000", "one past the image");
        assert_eq!(label(0x7ff6_0000_0042, &modules, own), "runtime+0x42");
        assert_eq!(label(0x7ffa_0000_0010, &modules, own), "ntdll.dll+0x10");
        assert_eq!(label(0x10, &modules, own), "?0x10");
    }

    #[test]
    fn accesses_are_counted_by_origin_and_by_what_they_touched() {
        let mut t = Tally::default();
        let a = Origin::Code(0x1000);
        let b = Origin::Runtime("shadow.rs", 12);
        t.note(a, false, 5 * BLOCK + 8, 4, Touch::GpuDwords);
        t.note(a, true, 5 * BLOCK + 0x2000, 8, Touch::Neighbour);
        t.note(a, false, 6 * BLOCK, 4, Touch::Neighbour);
        t.note(b, false, 7 * BLOCK, 64, Touch::Unknown);
        let top = t.top(40);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].0, a);
        let row = top[0].1;
        assert_eq!((row.count, row.reads, row.writes, row.blocks.len()), (3, 2, 1, 2));
        assert_eq!(row.touch, [1, 0, 2, 0]);
        assert_eq!(row.sizes, vec![4, 8]);
        assert_eq!(row.last, (6 * BLOCK, 0));
        assert_eq!(t.total(), [1, 0, 2, 1]);
        assert_eq!(t.top(1).len(), 1, "only as many as asked");
        assert_eq!(t.origins(), 2);
    }

    #[test]
    fn a_touch_is_the_cards_dwords_its_page_or_a_neighbours() {
        let base = 9 * BLOCK;
        let runs = [(base + 0x1000, base + 0x1010), (base + 0x8000, base + 0x8004)];
        assert_eq!(classify(Some(&runs), base + 0x1008, 4), Touch::GpuDwords);
        assert_eq!(classify(Some(&runs), base + 0x0ffc, 8), Touch::GpuDwords, "straddles the start");
        assert_eq!(classify(Some(&runs), base + 0x1010, 4), Touch::GpuPage, "just after, same page");
        assert_eq!(classify(Some(&runs), base + 0x1ffc, 4), Touch::GpuPage);
        assert_eq!(classify(Some(&runs), base + 0x2000, 4), Touch::Neighbour, "the next page");
        assert_eq!(classify(Some(&runs), base, 0), Touch::Neighbour, "size not known: one byte");
        assert_eq!(classify(Some(&[]), base + 0x1008, 4), Touch::Neighbour, "the card wrote nothing");
        assert_eq!(classify(None, base, 4), Touch::Unknown);
    }

    #[test]
    fn the_cards_writes_are_the_dwords_that_differ() {
        let held = [0u8; 32];
        let mut gpu = held;
        gpu[4] = 1; // dword 1
        gpu[11] = 1; // dword 2: joins
        gpu[20] = 1; // dword 5
        assert_eq!(written_runs(0x100, &gpu, &held), vec![(0x104, 0x10c), (0x114, 0x118)]);
        assert!(written_runs(0x100, &held, &held).is_empty());
        // A tail shorter than a dword.
        let (g, h) = ([0u8, 0, 0, 0, 0, 7], [0u8; 6]);
        assert_eq!(written_runs(0, &g, &h), vec![(4, 6)]);
    }

    #[test]
    fn access_sizes_of_common_instructions() {
        let size = |b: &[u8]| access_size(b);
        assert_eq!(size(&[0x8B, 0x01]), Some(4)); // mov eax, [rcx]
        assert_eq!(size(&[0x48, 0x8B, 0x01]), Some(8)); // mov rax, [rcx]
        assert_eq!(size(&[0x66, 0x89, 0x01]), Some(2)); // mov [rcx], ax
        assert_eq!(size(&[0x88, 0x01]), Some(1)); // mov [rcx], al
        assert_eq!(size(&[0x0F, 0xB6, 0x01]), Some(1)); // movzx eax, byte [rcx]
        assert_eq!(size(&[0x0F, 0xB7, 0x01]), Some(2)); // movzx eax, word [rcx]
        assert_eq!(size(&[0x48, 0x63, 0x01]), Some(4)); // movsxd rax, dword [rcx]
        assert_eq!(size(&[0x0F, 0x10, 0x01]), Some(16)); // movups xmm0, [rcx]
        assert_eq!(size(&[0xF3, 0x0F, 0x10, 0x01]), Some(4)); // movss
        assert_eq!(size(&[0xF2, 0x0F, 0x10, 0x01]), Some(8)); // movsd
        assert_eq!(size(&[0xF3, 0x0F, 0x6F, 0x01]), Some(16)); // movdqu
        assert_eq!(size(&[0x66, 0x0F, 0x7E, 0x01]), Some(4)); // movd [rcx], xmm0
        assert_eq!(size(&[0x66, 0x48, 0x0F, 0x7E, 0x01]), Some(8)); // movq [rcx], xmm0
        assert_eq!(size(&[0xC5, 0xFA, 0x6F, 0x01]), Some(16)); // vmovdqu xmm0, [rcx]
        assert_eq!(size(&[0xC5, 0xFE, 0x6F, 0x01]), Some(32)); // vmovdqu ymm0, [rcx]
        assert_eq!(size(&[0xC5, 0xFA, 0x10, 0x01]), Some(4)); // vmovss
        assert_eq!(size(&[0xC4, 0xE2, 0x7D, 0x18, 0x01]), Some(4)); // vbroadcastss ymm0, [rcx]
        assert_eq!(size(&[0xF0, 0x48, 0x0F, 0xB1, 0x11]), Some(8)); // lock cmpxchg [rcx], rdx
        assert_eq!(size(&[0x83, 0x01, 0x01]), Some(4)); // add dword [rcx], 1
        assert_eq!(size(&[0xD9, 0x01]), None); // fld (x87)
        assert_eq!(size(&[0x62, 0xF1, 0x7C, 0x48, 0x10, 0x01]), None); // EVEX
        assert_eq!(size(&[]), None);
    }
}
