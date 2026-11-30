//! The census of `VICTORY_ACCESS_CENSUS=1`, in every build: per class of
//! title memory ([`Class`], by what the title declared of it), the bytes a
//! frame that
//!
//! * the write watch was asked about (`asked`, with the ms it took) and the
//!   guards were (`guarded`);
//! * the refreshes checked (`checked`) and the CPU copied up for the GPU to
//!   read (`up`: the stale pages a refresh copied, the title-memory side of
//!   the copies and fills);
//! * with `VICTORY_ADAPTIVE`, what nobody looked at: left out of askings or
//!   known clean by the bits (`quiet`), and refreshes answered by the copy's
//!   stamp with no walk (`stamped current`);
//! * the compares after the lists looked at (`compared`) and the ones put
//!   back into title memory from the GPU's bytes (`landed`);
//!
//! the CPU faults on guarded blocks (`reads`, `writes`: the title's CPU
//! touching memory the GPU wrote and the landing holds), the allocations by
//! size, and how many 64 KiB blocks hold ranges of two classes.
//!
//! A range that crosses classes is split by class. A refresh's copied bytes
//! are spread over the classes of its range by their share of it. Counting
//! changes nothing that is watched, refreshed, compared or landed; off, it
//! costs one load. One line every [`EVERY`] seconds ([`presented`]).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::{CLASSES, Class, DECLARED, Declarations, class_of, on};

/// Seconds between lines.
const EVERY: u64 = 5;

/// What is counted, per class.
#[derive(Clone, Copy)]
pub(crate) enum Looked {
    /// A kernel write-watch asking that answered: its range, and its time.
    Asked = 0,
    /// A guard asking (view memory, which the kernel cannot watch).
    Guarded,
    /// A refresh's range checked.
    Checked,
    /// Bytes copied for the GPU to read.
    Uploaded,
    /// A range compared after the lists.
    Compared,
    /// Bytes of it put back into title memory.
    Landed,
    /// Left out of an asking: read-only by `VICTORY_ADAPTIVE` (`crate::adapt`).
    Quiet,
    /// A refresh's range answered current by `VICTORY_ADAPTIVE`'s stamp
    /// (no dirty page there since it was last proved: nothing walked).
    Stamped,
}
const LOOKED: usize = 8;
/// Then: ms of the askings, CPU read faults, CPU write faults.
const MS: usize = LOOKED;
const READS: usize = LOOKED + 1;
const WRITES: usize = LOOKED + 2;
const FIELDS: usize = LOOKED + 3;

/// Allocation size buckets: under 64 KiB, under 1 MiB, under 16 MiB, more.
pub(crate) const BUCKETS: usize = 4;

fn bucket(len: usize) -> usize {
    match len {
        0..0x1_0000 => 0,
        0x1_0000..0x10_0000 => 1,
        0x10_0000..0x100_0000 => 2,
        _ => 3,
    }
}

/// The counts. All atomics: no lock where the counting is called.
pub(crate) struct Tally {
    by: [[AtomicU64; FIELDS]; CLASSES],
    /// Allocations declared (own ranges), and their bytes, by class and size.
    allocs: [[AtomicU64; BUCKETS]; CLASSES],
    alloc_bytes: [[AtomicU64; BUCKETS]; CLASSES],
}

/// What [`Tally::take`] returns.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Taken {
    pub by: [[u64; FIELDS]; CLASSES],
    pub allocs: [[u64; BUCKETS]; CLASSES],
    pub alloc_bytes: [[u64; BUCKETS]; CLASSES],
}

impl Tally {
    pub(crate) const fn new() -> Tally {
        Tally {
            by: [const { [const { AtomicU64::new(0) }; FIELDS] }; CLASSES],
            allocs: [const { [const { AtomicU64::new(0) }; BUCKETS] }; CLASSES],
            alloc_bytes: [const { [const { AtomicU64::new(0) }; BUCKETS] }; CLASSES],
        }
    }

    fn add(&self, class: Class, field: usize, n: u64) {
        self.by[class as usize][field].fetch_add(n, Relaxed);
    }

    /// `[at, at + len)` was looked at, as `what`; `us` is the time it took
    /// (spread by bytes over the classes, for the askings).
    pub(crate) fn count(&self, declarations: &Declarations, what: Looked, at: usize, len: usize, us: u64) {
        declarations.pieces(at, len, |n, d| {
            let class = class_of(d);
            self.add(class, what as usize, n as u64);
            if us > 0 {
                self.add(class, MS, us * n as u64 / len as u64);
            }
        });
    }

    /// `copied` bytes of a refresh of `[at, at + len)`: shared out by the
    /// classes' share of the range.
    pub(crate) fn share(&self, declarations: &Declarations, what: Looked, at: usize, len: usize, bytes: usize) {
        declarations.pieces(at, len, |n, d| {
            self.add(class_of(d), what as usize, (bytes as u128 * n as u128 / len as u128) as u64);
        });
    }

    pub(crate) fn allocated(&self, class: Class, len: usize) {
        let b = bucket(len);
        self.allocs[class as usize][b].fetch_add(1, Relaxed);
        self.alloc_bytes[class as usize][b].fetch_add(len as u64, Relaxed);
    }

    pub(crate) fn fault(&self, class: Class, write: bool) {
        self.add(class, if write { WRITES } else { READS }, 1);
    }

    /// Since the last time: the counts, from now on 0.
    pub(crate) fn take(&self) -> Taken {
        Taken {
            by: self.by.each_ref().map(|row| row.each_ref().map(|c| c.swap(0, Relaxed))),
            allocs: self.allocs.each_ref().map(|row| row.each_ref().map(|c| c.swap(0, Relaxed))),
            alloc_bytes: self.alloc_bytes.each_ref().map(|row| row.each_ref().map(|c| c.swap(0, Relaxed))),
        }
    }
}

/// The one line, per frame over `frames`.
pub(crate) fn line_of(t: &Taken, frames: f64, live: &[u64; CLASSES], mixing: super::Mixing) -> String {
    let frames = frames.max(1.0);
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let per = |v: u64| v as f64 / frames;
    let mut classes = Vec::new();
    for class in Class::ALL {
        let c = &t.by[class as usize];
        let a = &t.allocs[class as usize];
        let ab = &t.alloc_bytes[class as usize];
        classes.push(format!(
            "{}: watch {:.1} MB {:.2} ms, guards {:.1} MB, checked {:.1} MB, up {:.1} MB, compared {:.1} MB, landed {:.1} MB, quiet {:.1} MB, \
             stamped current {:.1} MB, \
             cpu faults {:.1} read {:.1} write; live {:.0} MB; allocs <64K {} ({:.1} MB) <1M {} ({:.1} MB) <16M {} ({:.1} MB) \
             more {} ({:.1} MB)",
            class.name(),
            mb(c[Looked::Asked as usize]),
            per(c[MS]) / 1e3,
            mb(c[Looked::Guarded as usize]),
            mb(c[Looked::Checked as usize]),
            mb(c[Looked::Uploaded as usize]),
            mb(c[Looked::Compared as usize]),
            mb(c[Looked::Landed as usize]),
            mb(c[Looked::Quiet as usize]),
            mb(c[Looked::Stamped as usize]),
            per(c[READS]),
            per(c[WRITES]),
            live[class as usize] as f64 / 1e6,
            a[0],
            ab[0] as f64 / 1e6,
            a[1],
            ab[1] as f64 / 1e6,
            a[2],
            ab[2] as f64 / 1e6,
            a[3],
            ab[3] as f64 / 1e6,
        ));
    }
    format!(
        "access census per frame ({frames:.0} frames; allocations over the interval): {}; 64 KiB blocks holding ranges of two \
         classes: {} of {} declared",
        classes.join(" | "),
        mixing.mixed,
        mixing.blocks
    )
}

static TALLY: Tally = Tally::new();

fn declarations() -> std::sync::RwLockReadGuard<'static, Declarations> {
    DECLARED.read().unwrap_or_else(|e| e.into_inner())
}

/// `[at, at + len)` (title addresses) was looked at, as `what`, in `us`
/// microseconds (0: not timed).
pub(crate) fn count(what: Looked, at: usize, len: usize, us: u64) {
    if !on() || len == 0 {
        return;
    }
    TALLY.count(&declarations(), what, at, len, us);
}

/// A refresh of `[at, at + len)` copied `copied` bytes for the GPU.
pub(crate) fn uploaded(at: usize, len: usize, copied: usize) {
    if !on() || len == 0 || copied == 0 {
        return;
    }
    TALLY.share(&declarations(), Looked::Uploaded, at, len, copied);
}

/// `len` bytes at `at` were compared after a submission and `written` of
/// them put back into title memory (shared out by the classes' share of the
/// range).
pub(crate) fn compared(at: usize, len: usize, written: usize) {
    if !on() || len == 0 {
        return;
    }
    let d = declarations();
    TALLY.count(&d, Looked::Compared, at, len, 0);
    if written > 0 {
        TALLY.share(&d, Looked::Landed, at, len, written);
    }
}

/// An allocation of its own of `len` bytes was declared as `class`.
pub(crate) fn allocated(class: Class, len: usize) {
    TALLY.allocated(class, len);
}

/// A title fault at `at` on a guarded block (`write`: a store).
pub(crate) fn fault(at: usize, write: bool) {
    if !on() {
        return;
    }
    let mut class = Class::Unknown;
    declarations().pieces(at, 1, |_, d| class = class_of(d));
    TALLY.fault(class, write);
}

/// Where the line was last made.
static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// A frame was presented: the line, once [`EVERY`] seconds have passed.
pub(crate) fn presented() {
    #[cfg(windows)]
    crate::adapt::presented();
    if !on() {
        return;
    }
    let frames = FRAMES.fetch_add(1, Relaxed) + 1;
    let Ok(mut last) = LAST.try_lock() else { return };
    let (since, before) = *last.get_or_insert((Instant::now(), 0));
    if since.elapsed() < Duration::from_secs(EVERY) {
        return;
    }
    *last = Some((Instant::now(), frames));
    drop(last);
    let taken = TALLY.take();
    let (live, mixing) = {
        let d = declarations();
        (d.live(), d.mixing())
    };
    tracing::info!("{}", line_of(&taken, (frames - before) as f64, &live, mixing));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declared() -> Declarations {
        let mut d = Declarations::default();
        d.declare(0x1_0000, 0x1_0000, 0x04 | 0x2000, true);
        d.declare(0x2_0000, 0x1_0000, 0x04 | 0x1000, true);
        d.declare(0x3_0000, 0x1_0000, 0x04, true);
        d
    }

    /// A constructed frame: what is counted adds up to the bytes looked at,
    /// memory nobody declared is unknown, and the time follows the bytes.
    #[test]
    fn the_counts_add_up() {
        let d = declared();
        let t = Tally::new();
        // Over rw (half), ro, cpu-only, and 0x8000 bytes of nothing.
        t.count(&d, Looked::Asked, 0x1_8000, 0x3_0000, 3000);
        t.count(&d, Looked::Compared, 0x3_f000, 0x2000, 0);
        t.count(&d, Looked::Landed, 0x1_0000, 0x100, 0);
        let taken = t.take();
        let col = |what: usize| Class::ALL.map(|c| taken.by[c as usize][what]);
        // [ro, rw, cpu, other, unknown]
        assert_eq!(col(Looked::Asked as usize), [0x1_0000, 0x8000, 0x1_0000, 0, 0x8000]);
        assert_eq!(col(Looked::Asked as usize).iter().sum::<u64>(), 0x3_0000);
        assert_eq!(col(MS).iter().sum::<u64>(), 3000, "{:?}", col(MS));
        assert_eq!(col(MS)[Class::GpuReadOnly as usize], 1000);
        assert_eq!(col(Looked::Compared as usize), [0, 0, 0x1000, 0, 0x1000]);
        assert_eq!(col(Looked::Landed as usize), [0, 0x100, 0, 0, 0]);
        // Taken: from now on 0.
        assert_eq!(t.take().by, [[0; FIELDS]; CLASSES]);
    }

    #[test]
    fn uploads_are_shared_by_class_and_faults_by_block() {
        let d = declared();
        let t = Tally::new();
        t.share(&d, Looked::Uploaded, 0x1_0000, 0x2_0000, 0x1000);
        t.fault(Class::GpuReadWrite, false);
        t.fault(Class::GpuReadWrite, true);
        t.fault(Class::Unknown, false);
        let taken = t.take();
        assert_eq!(taken.by[Class::GpuReadWrite as usize][Looked::Uploaded as usize], 0x800);
        assert_eq!(taken.by[Class::GpuReadOnly as usize][Looked::Uploaded as usize], 0x800);
        assert_eq!(taken.by[Class::GpuReadWrite as usize][READS], 1);
        assert_eq!(taken.by[Class::GpuReadWrite as usize][WRITES], 1);
        assert_eq!(taken.by[Class::Unknown as usize][READS], 1);
    }

    #[test]
    fn allocations_fall_in_size_buckets() {
        assert_eq!([0xffff, 0x1_0000, 0xf_ffff, 0x10_0000, 0xff_ffff, 0x100_0000].map(bucket), [0, 1, 1, 2, 2, 3]);
        let t = Tally::new();
        t.allocated(Class::CpuOnly, 0x1000);
        t.allocated(Class::CpuOnly, 0x2000);
        t.allocated(Class::GpuReadWrite, 64 << 20);
        let taken = t.take();
        assert_eq!(taken.allocs[Class::CpuOnly as usize], [2, 0, 0, 0]);
        assert_eq!(taken.alloc_bytes[Class::CpuOnly as usize][0], 0x3000);
        assert_eq!(taken.allocs[Class::GpuReadWrite as usize], [0, 0, 0, 1]);
    }

    #[test]
    fn the_line_names_each_class() {
        let d = declared();
        let t = Tally::new();
        t.count(&d, Looked::Compared, 0x1_0000, 2_000_000, 0);
        t.allocated(Class::GpuReadWrite, 0x1_0000);
        let line = line_of(&t.take(), 2.0, &d.live(), d.mixing());
        for name in ["gpu-ro:", "gpu-rw:", "cpu-only:", "other-bits:", "unknown:"] {
            assert!(line.contains(name), "{line}");
        }
        assert!(line.contains("gpu-rw: watch 0.0 MB 0.00 ms, guards 0.0 MB, checked 0.0 MB, up 0.0 MB, compared 0.0 MB"), "{line}");
        assert!(line.contains("<1M 1 (0.1 MB)"), "{line}");
        assert!(line.ends_with("0 of 3 declared"), "{line}");
    }
}
