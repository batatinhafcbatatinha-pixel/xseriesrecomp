//! `VICTORY_RAM_CENSUS`: where the process's private bytes are, one line
//! every `VICTORY_RAM_CENSUS_S` seconds (5), from a thread of its own.
//!
//! A walk of the address space (`VirtualQuery`) sorts every committed
//! region into a class ([`class_of`]); one page in sixteen of each
//! committed region is asked whether it is in physical memory
//! (`QueryWorkingSetEx`). The classes:
//! - title memory, private at console addresses (below 1 TiB): reserved,
//!   committed, in memory; of it what `VICTORY_RAM_LAZY` left reserved
//!   and committed on touch;
//! - title memory, views of its physical pages (mapped at console
//!   addresses) and the page pool (mapped, 1 GB and more): not private;
//! - write-combined private memory: the driver's memory behind the card's
//!   allocations and the upload heaps (D3D12);
//! - process heap segments (Rust allocations, 15.8 MB segments);
//! - other private allocations (copies' CPU sides, buffers shared with the
//!   card, caches), files and images.
//!
//! Beside them our own counters of what we hold: CPU sides of copies,
//! windows, staging blocks, list scratch, the card's memory groups.
//! What it costs: the walk takes about half a second of its thread (two
//! hundred thousand regions); it holds no lock of ours.

use std::sync::atomic::Ordering;

/// Console addresses lie below this.
const HOST: usize = 1 << 40;
/// One page asked about stands for this much.
const STEP: usize = 64 << 10;

/// The classes of committed memory.
pub(crate) const CLASSES: [&str; 9] = [
    "title private",
    "title views",
    "title page pool",
    "write-combined (driver: card allocations, upload heaps)",
    "process heap segments",
    "other private 1 MB and more",
    "other private under 1 MB",
    "files and mappings at host addresses",
    "programs",
];

/// A committed region's class, from its allocation's base and whole size,
/// its type and protection (pure, tested).
pub(crate) fn class_of(base: usize, whole: usize, kind: u32, protect: u32) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEM_MAPPED, PAGE_WRITECOMBINE};
    let console = base < HOST;
    if kind == MEM_IMAGE {
        8
    } else if kind == MEM_MAPPED {
        match (console, whole >= 1 << 30) {
            (false, _) => 7,
            (true, true) => 2,
            (true, false) => 1,
        }
    } else if console {
        0
    } else if protect & PAGE_WRITECOMBINE != 0 {
        3
    } else if whole == 0xfd_0000 {
        4
    } else if whole >= 1 << 20 {
        5
    } else {
        6
    }
}

/// One walk's sums: per class, committed and in-memory bytes; and the
/// title's private reserved bytes.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub(crate) struct Walk {
    pub(crate) committed: [u64; 9],
    pub(crate) present: [u64; 9],
    pub(crate) title_reserved: u64,
    pub(crate) regions: u64,
    pub(crate) ms: u64,
}

fn walk() -> Walk {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_FREE, MEM_PRIVATE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let started = std::time::Instant::now();
    // Allocation, start, bytes, state, type, protection.
    let mut regions: Vec<(usize, usize, usize, u32, u32, u32)> = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        if m.State != MEM_FREE {
            regions.push((m.AllocationBase as usize, m.BaseAddress as usize, m.RegionSize, m.State, m.Type, m.Protect));
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= at {
            break;
        }
        at = next;
    }
    let mut whole: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for r in &regions {
        *whole.entry(r.0).or_default() += r.2;
    }
    let mut w = Walk { regions: regions.len() as u64, ..Walk::default() };
    let mut asked: Vec<[usize; 2]> = Vec::with_capacity(4096);
    let mut stands: Vec<(usize, u64)> = Vec::with_capacity(4096);
    let flush = |asked: &mut Vec<[usize; 2]>, stands: &mut Vec<(usize, u64)>, present: &mut [u64; 9]| {
        use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: our own process; `asked` holds that many entries of two
        // words each, as the call fills them in.
        let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32) } != 0;
        if ok {
            for (a, &(class, bytes)) in asked.iter().zip(stands.iter()) {
                if a[1] & 1 != 0 {
                    present[class] += bytes;
                }
            }
        }
        asked.clear();
        stands.clear();
    };
    for r in &regions {
        if r.3 == MEM_RESERVE && r.4 == MEM_PRIVATE && r.0 < HOST {
            w.title_reserved += r.2 as u64;
        }
        if r.3 != MEM_COMMIT {
            continue;
        }
        let class = class_of(r.0, whole.get(&r.0).copied().unwrap_or(0), r.4, r.5);
        w.committed[class] += r.2 as u64;
        let mut offset = 0;
        while offset < r.2 {
            asked.push([r.1 + offset, 0]);
            stands.push((class, STEP.min(r.2 - offset) as u64));
            if asked.len() == 4096 {
                flush(&mut asked, &mut stands, &mut w.present);
            }
            offset += STEP;
        }
    }
    if !asked.is_empty() {
        flush(&mut asked, &mut stands, &mut w.present);
    }
    w.ms = started.elapsed().as_millis() as u64;
    w
}

/// Our own counters for the line, in bytes.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub(crate) struct Ours {
    pub(crate) private: u64,
    pub(crate) cpu_sides: u64,
    pub(crate) windows: u64,
    pub(crate) staging: u64,
    pub(crate) list_scratch: u64,
    pub(crate) card: u64,
    pub(crate) shared: u64,
    /// `VICTORY_RAM_LAZY`: noted lazily, committed on touch or by calls,
    /// faults.
    pub(crate) lazy: [u64; 3],
}

/// The line (pure, tested).
pub(crate) fn line(w: &Walk, o: &Ours) -> String {
    let mb = |b: u64| b >> 20;
    let classes: Vec<String> = (0..CLASSES.len())
        .filter(|&k| w.committed[k] > 0)
        .map(|k| format!("{} {} MB ({} in memory)", CLASSES[k], mb(w.committed[k]), mb(w.present[k])))
        .collect();
    let private_walked: u64 = [0, 3, 4, 5, 6].iter().map(|&k| w.committed[k]).sum();
    format!(
        "private bytes by owner (VICTORY_RAM_CENSUS, walk of {} regions in {} ms): process private {} MB, of it walked {} MB: {}; \
title private reserved and not committed {} MB, of it noted lazily (VICTORY_RAM_LAZY) {} MB, committed since on touch or by calls {} MB in {} faults; \
ours: CPU sides of copies {} MB, windows {} MB, staging blocks {} MB, list scratch {} MB; the card's memory {} MB, the PC's shared with it {} MB",
        w.regions,
        w.ms,
        mb(o.private),
        mb(private_walked),
        classes.join("; "),
        mb(w.title_reserved),
        mb(o.lazy[0]),
        mb(o.lazy[1]),
        o.lazy[2],
        mb(o.cpu_sides),
        mb(o.windows),
        mb(o.staging),
        mb(o.list_scratch),
        mb(o.card),
        mb(o.shared),
    )
}

/// Starts the census thread (once), if asked for.
pub(crate) fn start() {
    if !super::census_on() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let seconds = std::env::var("VICTORY_RAM_CENSUS_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(5)
            .clamp(1, 3600);
        let spawned = std::thread::Builder::new().name("victory-ram-census".into()).spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(seconds));
                let w = walk();
                let video = crate::host::host().and_then(|h| h.video_memory()).unwrap_or_default();
                let o = Ours {
                    private: super::private_bytes(),
                    cpu_sides: crate::shadow::PLAIN_BYTES[0].load(Ordering::Relaxed),
                    windows: crate::shadow::memory()[3],
                    staging: crate::pool::memory()[1] << 20,
                    list_scratch: crate::host::ALIVE[2].load(Ordering::Relaxed),
                    card: video[1],
                    shared: video[3],
                    lazy: super::lazy::BOOKS.each_ref().map(|n| n.load(Ordering::Relaxed)),
                };
                tracing::info!("{}", line(&w, &o));
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the memory census");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, PAGE_READWRITE, PAGE_WRITECOMBINE};

    #[test]
    fn classes_tell_owners_apart() {
        assert_eq!(class_of(0x1_0000_0000, 1 << 30, MEM_PRIVATE, PAGE_READWRITE), 0);
        assert_eq!(class_of(0x13_0000_0000, 4 << 30, MEM_MAPPED, PAGE_READWRITE), 2);
        assert_eq!(class_of(0x13_0000_0000, 64 << 10, MEM_MAPPED, PAGE_READWRITE), 1);
        let host = 0x7ff0_0000_0000;
        assert_eq!(class_of(host, 32 << 20, MEM_PRIVATE, PAGE_READWRITE | PAGE_WRITECOMBINE), 3);
        assert_eq!(class_of(host, 0xfd_0000, MEM_PRIVATE, PAGE_READWRITE), 4);
        assert_eq!(class_of(host, 32 << 20, MEM_PRIVATE, PAGE_READWRITE), 5);
        assert_eq!(class_of(host, 64 << 10, MEM_PRIVATE, PAGE_READWRITE), 6);
        assert_eq!(class_of(host, 1 << 30, MEM_MAPPED, PAGE_READWRITE), 7);
        assert_eq!(class_of(host, 1 << 20, MEM_IMAGE, PAGE_READWRITE), 8);
    }

    #[test]
    fn the_line_sums_private_classes() {
        let mut w = Walk { regions: 10, ms: 3, title_reserved: 2 << 30, ..Walk::default() };
        w.committed[0] = 3 << 30;
        w.present[0] = 300 << 20;
        w.committed[3] = 7 << 30;
        w.committed[2] = 4 << 30; // mapped: not private
        let o = Ours { private: 11 << 30, lazy: [1 << 30, 100 << 20, 1600], ..Ours::default() };
        let text = line(&w, &o);
        assert!(text.contains("process private 11264 MB, of it walked 10240 MB"), "{text}");
        assert!(text.contains("title private 3072 MB (300 in memory)"), "{text}");
        assert!(text.contains("noted lazily (VICTORY_RAM_LAZY) 1024 MB, committed since on touch or by calls 100 MB in 1600 faults"), "{text}");
    }

    #[test]
    fn a_walk_sees_our_own_commit() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};
        // SAFETY: an allocation of our own, touched, then let go.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 8 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        unsafe { std::ptr::write_bytes(at.cast::<u8>(), 1, 8 << 20) };
        let w = walk();
        assert!(w.regions > 0);
        assert!(w.committed.iter().sum::<u64>() >= 8 << 20);
        assert!(w.present.iter().sum::<u64>() > 0);
        // SAFETY: our own allocation, whole.
        unsafe { VirtualFree(at, 0, MEM_RELEASE) };
    }
}
