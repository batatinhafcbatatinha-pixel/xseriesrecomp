use super::*;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    VirtualQuery,
};
const MEM_WRITE_WATCH: u32 = 0x20_0000;
const KERNEL_PAGE: usize = 4096;

/// Write-watched memory of `blocks` blocks, given back when dropped.
struct Watched(usize, usize);

impl Watched {
    fn new(blocks: usize) -> Watched {
        // SAFETY: a fresh reservation.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(at, 0);
        crate::watch::install();
        Watched(at, blocks)
    }

    fn first(&self) -> usize {
        self.0 / BLOCK
    }

    fn last(&self) -> usize {
        self.first() + self.1
    }

    fn write(&self, block: usize, offset: usize) {
        // SAFETY: inside the reservation; a read-only block faults into the handler.
        unsafe { std::ptr::write_volatile((self.0 + block * BLOCK + offset) as *mut u32, 0x5a5a_5a5a) };
    }

    /// One asking of the whole at frame `frame`.
    fn ask(&self, frame: u64) -> Vec<(usize, u16)> {
        FRAME_IN_TEST.set(Some(frame));
        ask(self.first(), self.last(), crate::watch::kernel_written_raw).expect("write-watched")
    }

    fn protection(&self, block: usize) -> u32 {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer.
        unsafe { VirtualQuery((self.0 + block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
        info.Protect
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        forget(self.0, 0);
        // SAFETY: our reservation.
        unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
    }
}

fn setup() {
    ON_IN_TEST.set(true);
}

fn flaps(block: usize) -> u32 {
    field(state(block), FLAPS_MASK, FLAPS_SHIFT)
}

/// Asks every frame from `from` until the block is armed; the frame it was.
fn until_armed(w: &Watched, block: usize, from: u64) -> u64 {
    for frame in from..from + 2000 {
        w.ask(frame);
        if armed(w.first() + block) {
            return frame;
        }
    }
    panic!("never made read-only");
}

#[test]
fn hot_goes_cold_faults_and_is_hot_again() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(4);
    let base = 10_000;
    for (i, frame) in (base..base + 3).enumerate() {
        for b in 0..4 {
            w.write(b, 64 * i);
        }
        let pages = w.ask(frame);
        assert_eq!(pages.len(), 4, "every block written at frame {frame}");
    }
    for b in 0..4 {
        assert_eq!(class(w.first() + b), Class::Hot);
    }
    // Quiet for COLD_AFTER frames: all four made read-only together.
    let armed_at = until_armed(&w, 0, base + 3);
    assert_eq!(armed_at, base + 2 + COLD_AFTER);
    for b in 0..4 {
        assert!(armed(w.first() + b));
        assert_eq!(class(w.first() + b), Class::Cold);
        assert_eq!(w.protection(b), PAGE_READONLY);
    }
    assert!(quiet_blocks(w.first(), w.last()));
    assert!(hot_runs(w.first(), w.last()).is_empty());
    // Nothing asked of the kernel now, and nothing named.
    assert!(w.ask(armed_at + 1).is_empty());
    // A write: the block opens, the others stay read-only.
    let span = (w.0, w.0 + 4 * BLOCK);
    let before = epoch(span.0, span.1);
    let neighbour = epoch(span.0, span.0 + BLOCK);
    w.write(2, 3 * KERNEL_PAGE + 8);
    assert_ne!(epoch(span.0, span.1), before, "an open moves the blocks' counter");
    assert_eq!(epoch(span.0, span.0 + BLOCK), neighbour, "and no other block's");
    assert!(!armed(w.first() + 2));
    assert_eq!(class(w.first() + 2), Class::Hot);
    assert_eq!(w.protection(2), PAGE_READWRITE);
    for b in [0, 1, 3] {
        assert!(armed(w.first() + b));
    }
    assert_eq!(hot_runs(w.first(), w.last()), vec![(w.first() + 2, w.first() + 3)]);
    // The next asking names the page part written, and that alone.
    assert_eq!(w.ask(armed_at + 2), vec![(w.first() + 2, 1 << 3)]);
}

#[test]
fn immutable_then_written() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(1);
    let base = 20_000;
    w.write(0, 0);
    assert_eq!(w.ask(base).len(), 1);
    until_armed(&w, 0, base + 1);
    assert_eq!(class(w.first()), Class::Immutable);
    w.write(0, BLOCK - 4);
    assert_eq!(class(w.first()), Class::Hot);
    assert!(!armed(w.first()));
    assert_eq!(w.ask(base + 100), vec![(w.first(), 1 << 15)]);
}

#[test]
fn a_partial_write_names_only_its_page() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(2);
    let base = 30_000;
    w.ask(base);
    until_armed(&w, 1, base + 1);
    w.write(1, 5 * KERNEL_PAGE + 100);
    w.write(1, 9 * KERNEL_PAGE);
    let pages = w.ask(base + 500);
    assert_eq!(pages, vec![(w.first() + 1, 1 << 5 | 1 << 9)]);
    assert!(armed(w.first()), "the neighbour stays read-only");
}

#[test]
fn a_write_just_before_the_guard_keeps_the_block_hot() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(1);
    let base = 40_000;
    w.ask(base);
    for frame in base + 1..base + COLD_AFTER {
        assert!(w.ask(frame).is_empty());
    }
    // In the kernel's bits before the asking that would have armed it.
    w.write(0, 7 * KERNEL_PAGE);
    assert_eq!(w.ask(base + COLD_AFTER), vec![(w.first(), 1 << 7)]);
    assert!(!armed(w.first()));
}

#[test]
fn views_are_never_made_read_only() {
    let _watch = crate::test_serial::watch();
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, UnmapViewOfFile,
    };
    setup();
    // SAFETY: a fresh section of two blocks, shown at two addresses.
    let section = unsafe {
        CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, (2 * BLOCK) as u32, std::ptr::null())
    };
    assert!(!section.is_null());
    // SAFETY: as above.
    let (a, b) = unsafe { (MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK), MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)) };
    let (a, b) = (a.Value as usize, b.Value as usize);
    assert!(a != 0 && b != 0);
    for frame in 50_000..50_000 + 4 * COLD_AFTER {
        FRAME_IN_TEST.set(Some(frame));
        // Not write-watched: the kernel refuses, nothing is classed.
        assert!(ask(a / BLOCK, a / BLOCK + 2, crate::watch::kernel_written_raw).is_none());
    }
    assert!(!any_armed(a / BLOCK, a / BLOCK + 2) && !any_armed(b / BLOCK, b / BLOCK + 2));
    // SAFETY: inside the views; ours to unmap.
    unsafe {
        // A write through one view is at the other, with no fault of ours.
        std::ptr::write_volatile(b as *mut u32, 7);
        assert_eq!(std::ptr::read_volatile(a as *const u32), 7);
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: a as *mut _ });
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: b as *mut _ });
        CloseHandle(section);
    }
}

#[test]
fn freed_memory_is_opened_and_forgotten() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(3);
    let base = 60_000;
    w.ask(base);
    until_armed(&w, 0, base + 1);
    assert!(quiet_blocks(w.first(), w.last()));
    // A part given back, then the whole allocation (no length).
    forget(w.0 + BLOCK, BLOCK);
    assert!(!armed(w.first() + 1) && armed(w.first()));
    assert_eq!(class(w.first() + 1), Class::Unseen);
    assert_eq!(w.protection(1), PAGE_READWRITE);
    forget(w.0, 0);
    for b in 0..3 {
        assert!(!armed(w.first() + b));
        assert_eq!(class(w.first() + b), Class::Unseen);
        assert_eq!(w.protection(b), PAGE_READWRITE);
    }
    // Memory there anew starts hot.
    w.ask(base + 1000);
    assert_eq!(class(w.first()), Class::Hot);
}

#[test]
fn a_kernel_write_into_a_cold_block_is_seen() {
    let _watch = crate::test_serial::watch();
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    setup();
    let w = Watched::new(1);
    let base = 70_000;
    w.ask(base);
    until_armed(&w, 0, base + 1);
    let source = [0x11u8; 256];
    let read = |to: usize| {
        let mut done = 0;
        // SAFETY: our own memory on both sides; the kernel writes `to`.
        unsafe { ReadProcessMemory(GetCurrentProcess(), source.as_ptr().cast(), to as *mut _, source.len(), &mut done) != 0 }
    };
    let to = w.0 + 2 * KERNEL_PAGE;
    // The kernel's write does not fault into the handler: read-only, it fails.
    assert!(!read(to), "the guard is real");
    // Told first (as `crate::watch::kernel_writing` does), it goes in.
    release(to, source.len(), Who::Kernel);
    assert!(read(to));
    assert_eq!(class(w.first()), Class::Hot);
    assert_eq!(w.ask(base + 500), vec![(w.first(), 1 << 2)]);
}

#[test]
fn a_flapping_block_waits_longer_each_time() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(1);
    let base = 80_000;
    w.write(0, 0);
    w.ask(base);
    w.write(0, 0);
    w.ask(base + 1);
    let mut wrote = base + 1;
    let mut waits = Vec::new();
    for _ in 0..3 {
        let at = until_armed(&w, 0, wrote + 1);
        waits.push(at - wrote);
        // Written right after: a flap.
        w.write(0, 0);
        wrote = at + 1;
        w.ask(wrote);
    }
    assert_eq!(waits, vec![COLD_AFTER, 2 * COLD_AFTER, 4 * COLD_AFTER]);
    assert_eq!(flaps(w.first()), 3);
    // Read-only long before its next write: a change of behaviour, one flap less.
    let at = until_armed(&w, 0, wrote + 1);
    FRAME_IN_TEST.set(Some(at + LONG));
    w.write(0, 0);
    assert_eq!(flaps(w.first()), 2);
}

#[test]
fn card_blocks_wait_longer() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(1);
    let base = 90_000;
    w.ask(base);
    FRAME_IN_TEST.set(Some(base + 1));
    release(w.0, BLOCK, Who::Card);
    assert_eq!(class(w.first()), Class::Card);
    let at = until_armed(&w, 0, base + 2);
    assert_eq!(at - (base + 1), 4 * COLD_AFTER);
}

#[test]
fn a_note_moves_its_blocks_counter_alone() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(3);
    w.ask(95_000);
    until_armed(&w, 0, 95_001);
    let (one, two) = ((w.0, w.0 + BLOCK), (w.0 + 2 * BLOCK, w.0 + 3 * BLOCK));
    let (a, b) = (epoch(one.0, one.1), epoch(two.0, two.1));
    // Our own write, told to the journal: its block alone.
    release(one.0, 16, Who::Kernel);
    crate::watch::wrote(one.0, 16);
    assert_ne!(epoch(one.0, one.1), a);
    assert_eq!(epoch(two.0, two.1), b);
}

#[test]
fn remapped_memory_is_opened_and_forgotten() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(2);
    let base = 96_000;
    w.ask(base);
    until_armed(&w, 1, base + 1);
    let before = epoch(w.0, w.0 + 2 * BLOCK);
    // The runtime maps something else there (the title's remap): its notes go.
    crate::watch::title_memory_remapped(w.0 + BLOCK, BLOCK);
    assert!(!armed(w.first() + 1) && armed(w.first()));
    assert_eq!(class(w.first() + 1), Class::Unseen);
    assert_eq!(w.protection(1), PAGE_READWRITE);
    assert_ne!(epoch(w.0, w.0 + 2 * BLOCK), before, "copies over it prove themselves again");
    crate::watch::title_memory_freed(w.0, 2 * BLOCK);
    assert!(!armed(w.first()));
    assert_eq!(w.protection(0), PAGE_READWRITE);
}

#[test]
fn the_watch_answers_read_only_blocks_without_asking_and_sees_their_writes() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(2);
    let (start, end) = (w.0, w.0 + 2 * BLOCK);
    FRAME_IN_TEST.set(Some(97_000));
    let (_, before) = crate::watch::writes(start, end, false).expect("write-watched");
    for frame in 97_001..97_100 {
        FRAME_IN_TEST.set(Some(frame));
        crate::watch::writes(start, end, false).expect("write-watched");
        if quiet_blocks(w.first(), w.last()) {
            break;
        }
    }
    assert!(quiet_blocks(w.first(), w.last()));
    let (taken, pages) = crate::watch::writes(start, end, false).expect("known by the read-only blocks");
    assert_eq!(pages, before, "nothing new while read-only");
    w.write(1, 4 * KERNEL_PAGE);
    let (_, pages) = crate::watch::writes(start, end, false).expect("write-watched");
    assert!(pages.iter().any(|&(page, at)| page == w.first() + 1 && at > taken), "{pages:?}");
}

#[test]
fn neighbours_are_opened_in_one_call() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(6);
    let base = 70_000;
    w.ask(base);
    until_armed(&w, 0, base + 1);
    let mut taken = Vec::new();
    for b in 0..6 {
        let block = w.first() + b;
        if let Some(p) = piece(block)
            && take_armed(p, block)
        {
            taken.push(block);
        }
    }
    assert_eq!(taken.len(), 6, "all armed together");
    assert_eq!(open_blocks(&taken, Who::Kernel), 1, "one VirtualProtect for the run");
    for b in 0..6 {
        assert_eq!(w.protection(b), PAGE_READWRITE);
        assert!(!armed(w.first() + b));
    }
    // A gap makes two calls.
    // (The count of blocks read-only is global: these two stand for armed ones.)
    ARMED_NOW.fetch_add(2, Ordering::Relaxed);
    assert_eq!(open_blocks(&[w.first(), w.first() + 2], Who::Kernel), 2);
}

#[test]
fn locks_count_waits_and_hold_time_with_the_clocks_on() {
    let _watch = crate::test_serial::watch();
    static M: Mutex<u32> = Mutex::new(0);
    setup();
    let taken = LOCK_STAT[Lock::Deferred as usize][0].load(Ordering::Relaxed);
    let held = LOCK_STAT[Lock::Deferred as usize][3].load(Ordering::Relaxed);
    {
        let mut g = lock(Lock::Deferred, &M);
        *g += 1;
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(LOCK_STAT[Lock::Deferred as usize][0].load(Ordering::Relaxed) > taken);
    assert!(LOCK_STAT[Lock::Deferred as usize][3].load(Ordering::Relaxed) >= held + 1_000_000, "held for 2 ms");
    // A second thread meets it held: a wait. (It says when it is about to
    // lock; a loaded machine may start it late, so the scene is repeated.)
    let waits = LOCK_STAT[Lock::Deferred as usize][1].load(Ordering::Relaxed);
    for _ in 0..20 {
        let g = lock(Lock::Deferred, &M);
        let about = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = about.clone();
        let other = std::thread::spawn(move || {
            ON_IN_TEST.set(true);
            flag.store(true, Ordering::SeqCst);
            drop(lock(Lock::Deferred, &M));
        });
        while !about.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        drop(g);
        other.join().unwrap();
        if LOCK_STAT[Lock::Deferred as usize][1].load(Ordering::Relaxed) > waits {
            return;
        }
    }
    panic!("no wait was counted in 20 tries");
}

#[test]
fn runs_apart_by_a_few_blocks_are_one_call_with_the_merge_gap() {
    let runs = [(0, 4), (6, 8), (20, 22), (23, 30)];
    // No gap: each run its own call.
    assert_eq!(merge_runs(&runs, 0), runs.to_vec());
    // Two blocks: the first two join, the third and fourth do (one apart).
    assert_eq!(merge_runs(&runs, 2), vec![(0, 8), (20, 30)]);
    // Large: one call over everything, never past the ends.
    assert_eq!(merge_runs(&runs, 100), vec![(0, 30)]);
    assert!(merge_runs(&[], 5).is_empty());
}

#[test]
fn calls_made_together_answer_in_the_order_of_the_calls() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(8);
    w.write(1, 0);
    w.write(5, 8);
    w.write(7, 16);
    let f = w.first();
    let calls = vec![(f, f + 2), (f + 2, f + 4), (f + 4, f + 6), (f + 6, f + 8)];
    let answer = asked_together(calls, crate::watch::kernel_written_raw).expect("write-watched");
    let pages: Vec<usize> = answer.iter().map(|p| p.0).collect();
    assert_eq!(pages, vec![f + 1, f + 5, f + 7]);
    // Reset by the asking: nothing is found again.
    assert!(asked_together(vec![(f, f + 4), (f + 4, f + 8)], crate::watch::kernel_written_raw).expect("watched").is_empty());
}

static FAIL_SECOND_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The kernel's answer, but the second call of each asking fails (a hot run
/// across two reservations).
fn fail_second(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    if FAIL_SECOND_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 1 {
        return None;
    }
    crate::watch::kernel_written_raw(first, last)
}

#[test]
fn a_failed_call_keeps_what_the_calls_before_it_reset() {
    let _watch = crate::test_serial::watch();
    setup();
    let w = Watched::new(3);
    let base = 60_000;
    // Blocks 0 and 2 written every frame, 1 quiet until it is made read-only:
    // the asking is two calls, one per hot run.
    let mut frame = base;
    while !armed(w.first() + 1) {
        w.write(0, 0);
        w.write(2, 0);
        w.ask(frame);
        frame += 1;
        assert!(frame < base + 2000, "block 1 never made read-only");
    }
    assert_eq!(hot_runs(w.first(), w.last()), vec![(w.first(), w.first() + 1), (w.first() + 2, w.first() + 3)]);
    let _ = take_orphans();
    w.write(0, 4 * KERNEL_PAGE);
    w.write(2, 0);
    FAIL_SECOND_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
    FRAME_IN_TEST.set(Some(frame));
    assert!(ask(w.first(), w.last(), fail_second).is_none());
    // The first call reset block 0's page: it is handed over, not lost.
    assert_eq!(take_orphans(), vec![(w.first(), 1 << 4)]);
    assert!(crate::watch::kernel_written_raw(w.first(), w.first() + 1).expect("write-watched").is_empty());
}
