//! `VICTORY_RAM_GIVE` (its own switch only; not part of `VICTORY_RAM=2`): physical memory the process holds
//! for nobody is handed back to the system, from the census thread, never
//! on a frame's path.
//!
//! 1. Our views of the title's physical-page sections at host addresses
//!    (the HLE's `Section::window`, a view of a whole section through which
//!    DirectStorage writes and lazy views read; `crate::inplace`'s beside
//!    views) put every page they touch in the working set and keep it
//!    there. A page a title view also shows stays in memory through that
//!    view whatever ours does; a page no title view shows (data loaded for
//!    later, or pages the title unmapped) is held in memory by our view
//!    alone. The pass takes our views' pages out of the working set
//!    (`VirtualUnlock` on their committed parts, the documented way): the
//!    first kind loses only an extra working-set entry; the second becomes
//!    the system's to keep (standby) or reuse when it needs memory. The
//!    section keeps every byte: the next touch through our view is a soft
//!    fault, or a read from the page file if the system took the page.
//!    The census shows how much only our views held ("only through runtime
//!    views"), the hard faults per second, and here what came back
//!    between passes (pages our views touched again).
//! 2. The process heaps give back free memory they keep committed
//!    (`HeapSetInformation(HeapOptimizeResources)` on all of them); its
//!    time is said (the heaps are locked while it runs).
//!
//! When: every `VICTORY_RAM_GIVE_S` seconds (30; heaps every second
//! pass), only while the PC's available memory is under half of it. Pages
//! that come back slow the passes down: more than half of what a pass let
//! go back by the next doubles the wait (up to eight times), under a tenth
//! halves it again.

use std::time::{Duration, Instant};

use super::owners::Owner;

const MB: u64 = 1 << 20;

/// The books of the passes.
#[derive(Default, Debug)]
pub(crate) struct Give {
    last: Option<Instant>,
    /// The wait's multiple of the base: 1 to 8.
    slow: u32,
    /// Views: passes, bytes let go at the first and since, bytes that came
    /// back at the passes after the first, ms.
    passes: u64,
    first: u64,
    let_go: u64,
    came_back: u64,
    view_ms: f64,
    /// Heaps: passes, ms in all, the longest ms.
    heap_passes: u64,
    heap_ms: f64,
    heap_most: f64,
    skipped: u64,
}

fn base() -> Duration {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_secs(*S.get_or_init(|| {
        std::env::var("VICTORY_RAM_GIVE_S").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30).clamp(5, 3600)
    }))
}

impl Give {
    /// A pass if one is due.
    pub(crate) fn maybe_pass(&mut self) {
        let wait = base() * self.slow.max(1);
        if self.last.is_some_and(|t| t.elapsed() < wait) {
            return;
        }
        self.last = Some(Instant::now());
        let m = super::sys::machine();
        if m[0] > 0 && m[1] > m[0] / 2 {
            self.skipped += 1;
            return;
        }
        let began = Instant::now();
        let held = views_out(&runtime_views());
        self.view_ms += began.elapsed().as_secs_f64() * 1e3;
        if self.passes == 0 {
            self.first = held;
        } else {
            self.came_back += held;
            self.slow = next_slow(self.slow, held, self.last_let_go());
        }
        self.let_go += held;
        self.passes += 1;
        if self.passes % 2 == 1 {
            let ms = heaps_trimmed();
            self.heap_passes += 1;
            self.heap_ms += ms;
            self.heap_most = self.heap_most.max(ms);
        }
    }

    fn last_let_go(&self) -> u64 {
        if self.passes <= 1 { self.first } else { self.came_back / (self.passes - 1).max(1) }
    }

    /// For the census line.
    pub(crate) fn say(&self) -> String {
        if !super::give_on() {
            return "off".to_owned();
        }
        format!(
            "runtime views out of the working set: {} passes in {:.1} ms, {} MB at the first, {} MB came back since (rebuilt by soft faults), wait x{}; \
heaps optimised {} times in {:.1} ms (longest {:.1} ms); {} passes skipped with the PC's memory over half free",
            self.passes,
            self.view_ms,
            self.first / MB,
            self.came_back / MB,
            self.slow.max(1),
            self.heap_passes,
            self.heap_ms,
            self.heap_most,
            self.skipped,
        )
    }
}

/// The next wait multiple from what came back since the last pass (`back`)
/// against what that pass let go (`before`) (pure, tested).
pub(crate) fn next_slow(slow: u32, back: u64, before: u64) -> u32 {
    let slow = slow.max(1);
    if before > 0 && back * 2 > before {
        (slow * 2).min(8)
    } else if back * 10 < before {
        (slow / 2).max(1)
    } else {
        slow
    }
}

/// Our views of title sections: noted ([`super::owners`]) and beside
/// views (`crate::inplace`).
fn runtime_views() -> Vec<(usize, usize)> {
    let mut v = super::owners::of(Owner::RuntimeViews);
    v.extend(crate::inplace::census_views().1.into_iter().map(|(at, len, _)| (at, len)));
    v.sort_unstable();
    v.dedup();
    v
}

/// Takes the pages of `views` out of the working set; the bytes that were
/// in it.
pub(crate) fn views_out(views: &[(usize, usize)]) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery, VirtualUnlock};
    let mut held = 0u64;
    for &(at, len) in views {
        let end = at + len;
        let mut p = at;
        while p < end {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(p as *const _, &mut m, size_of_val(&m)) } == 0 {
                break;
            }
            let (from, to) = (m.BaseAddress as usize, (m.BaseAddress as usize + m.RegionSize).min(end));
            if to <= p {
                break;
            }
            if m.State == MEM_COMMIT && m.AllocationBase as usize == at {
                held += resident(p, to - p);
                // SAFETY: committed pages of our own view; unlocking pages
                // that are not locked takes them out of the working set
                // and fails, as expected. The view's bytes are not touched.
                unsafe { VirtualUnlock(p as *const _, to - p) };
            }
            p = to.max(from + 1);
        }
    }
    held
}

/// The bytes of `[at, at + len)` in the working set.
pub(crate) fn resident(at: usize, len: usize) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const BATCH: usize = 1 << 14;
    let mut asked: Vec<[usize; 2]> = Vec::with_capacity(BATCH);
    let mut n = 0u64;
    let mut page = at & !0xfff;
    while page < at + len {
        asked.clear();
        while page < at + len && asked.len() < BATCH {
            asked.push([page, 0]);
            page += 4096;
        }
        // SAFETY: our own process; entries of two words each, as the call
        // fills them in.
        let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32) } != 0;
        if ok {
            n += asked.iter().filter(|a| a[1] & 1 != 0).count() as u64;
        }
    }
    n * 4096
}

/// `HeapOptimizeResources` on every heap of the process; its ms.
fn heaps_trimmed() -> f64 {
    use windows_sys::Win32::System::Memory::HeapSetInformation;
    /// `HEAP_OPTIMIZE_RESOURCES_INFORMATION`, version 1.
    #[repr(C)]
    struct Optimize {
        version: u32,
        flags: u32,
    }
    const HEAP_OPTIMIZE_RESOURCES: i32 = 3;
    let mut info = Optimize { version: 1, flags: 0 };
    let began = Instant::now();
    // SAFETY: no heap given (all of them), the documented structure.
    unsafe {
        HeapSetInformation(std::ptr::null_mut(), HEAP_OPTIMIZE_RESOURCES, (&raw mut info).cast(), size_of::<Optimize>())
    };
    began.elapsed().as_secs_f64() * 1e3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wait_follows_what_comes_back() {
        assert_eq!(next_slow(1, 60, 100), 2);
        assert_eq!(next_slow(8, 60, 100), 8);
        assert_eq!(next_slow(4, 5, 100), 2);
        assert_eq!(next_slow(1, 5, 100), 1);
        assert_eq!(next_slow(2, 30, 100), 2);
        assert_eq!(next_slow(0, 0, 0), 1);
    }

    /// Our view's pages leave the working set; the title's view keeps its
    /// pages and every byte; touching ours again reads the same bytes and
    /// brings them back (what the next pass counts as come back).
    #[test]
    fn our_view_lets_go_and_the_bytes_stay() {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, SEC_RESERVE,
            UnmapViewOfFile, VirtualAlloc,
        };
        const LEN: usize = 4 << 20;
        // SAFETY: a reserved section of our own, its first half committed,
        // mapped twice, written, let go at the end.
        unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE, 0, LEN as u32, std::ptr::null());
            assert!(!section.is_null());
            let title = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN / 2).Value as usize;
            let ours = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as usize;
            assert!(title != 0 && ours != 0);
            assert!(!VirtualAlloc(ours as *const _, LEN / 2, MEM_COMMIT, PAGE_READWRITE).is_null());
            for p in (0..LEN / 2).step_by(4096) {
                *((ours + p) as *mut u8) = (p / 4096) as u8;
            }
            // The title's view shows the first quarter only.
            for p in (0..LEN / 4).step_by(4096) {
                std::ptr::read_volatile((title + p) as *const u8);
            }
            let held = views_out(&[(ours, LEN)]);
            assert!(held >= (LEN / 2 - 64 * 4096) as u64, "{held}");
            assert!(resident(ours, LEN / 2) < (LEN / 8) as u64, "our view let go");
            assert!(resident(title, LEN / 4) > (LEN / 8) as u64, "the title's view keeps its pages");
            for p in (0..LEN / 2).step_by(4096) {
                assert_eq!(*((ours + p) as *const u8), (p / 4096) as u8);
            }
            assert!(resident(ours, LEN / 2) > (LEN / 4) as u64, "touched again, back");
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: title as *mut _ });
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: ours as *mut _ });
            CloseHandle(section);
        }
    }

    #[test]
    fn heaps_can_be_optimised() {
        let v: Vec<Vec<u8>> = (0..64).map(|i| vec![i as u8; 64 << 10]).collect();
        drop(v);
        assert!(heaps_trimmed() >= 0.0);
    }
}
