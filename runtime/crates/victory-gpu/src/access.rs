//! What the title declared of its memory when it asked for it: how its own
//! processor may reach each range and the GPU access bits it asked for with
//! it (`XMemVirtualAlloc`'s protection, kept by `victory-hle`'s xmem module
//! before it masks the console bits off), per range, removed on free.
//!
//! Kept only with `VICTORY_ACCESS_CENSUS=1` ([`on`]; off by default): off,
//! the allocation calls take no lock here and the counting calls cost one
//! load. Nothing here changes what is watched, refreshed, compared or
//! landed. The record exists for a census ([`census`], every build): per
//! class of memory, how many bytes a frame the write watch is asked about,
//! the refreshes upload, the compares look at and the landings put back,
//! and how many CPU faults fall on guarded blocks. Memory no allocation call
//! declared (the host heap, our own, the title's plain `VirtualAlloc`) is
//! class [`Class::Unknown`], never guessed.
//!
//! Ported from the Whiplash NVIDIA fork (GPL-3.0): the range map, with the
//! classes of this tree.

pub(crate) mod census;

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// The console's GPU access bits of a protection (0x800 to 0x40000).
pub const CARD_BITS: u32 = 0x7_f800;
/// GPU read bits: the same bits `victory-hle`'s `is_gpu_readonly` calls
/// read-only.
const CARD_READS: u32 = 0x1000 | 0x8000;
/// GPU read-write bits.
const CARD_WRITES: u32 = 0x2000 | 0x1_0000;
/// The console's write-combining bit.
const WRITE_COMBINED: u32 = 0x400;

/// How the title's processor may reach a range, by the host protection it
/// asked for (the low byte).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuReach {
    /// `PAGE_NOACCESS`, or no protection at all.
    None,
    /// Read or execute, no write.
    Reads,
    /// Writable, cached.
    ReadsWrites,
    /// Writable, write-combined: written, not read back.
    WritesCombined,
}

impl CpuReach {
    pub fn of(protect: u32) -> CpuReach {
        const WRITES: u32 = 0x04 | 0x08 | 0x40 | 0x80;
        const READS: u32 = 0x02 | 0x10 | 0x20;
        match protect & 0xff {
            p if p & WRITES != 0 && protect & WRITE_COMBINED != 0 => CpuReach::WritesCombined,
            p if p & WRITES != 0 => CpuReach::ReadsWrites,
            p if p & READS != 0 => CpuReach::Reads,
            _ => CpuReach::None,
        }
    }
}

/// The class of a range of memory, by what the title declared of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Class {
    /// GPU read bits and no GPU write bit.
    GpuReadOnly = 0,
    /// Any GPU write bit.
    GpuReadWrite = 1,
    /// No GPU access bit at all.
    CpuOnly = 2,
    /// GPU bits that are none of the above (bits whose meaning is not
    /// established).
    OtherBits = 3,
    /// No allocation call declared it.
    Unknown = 4,
}

/// The number of classes.
pub const CLASSES: usize = 5;

impl Class {
    pub const ALL: [Class; CLASSES] =
        [Class::GpuReadOnly, Class::GpuReadWrite, Class::CpuOnly, Class::OtherBits, Class::Unknown];

    pub fn name(self) -> &'static str {
        match self {
            Class::GpuReadOnly => "gpu-ro",
            Class::GpuReadWrite => "gpu-rw",
            Class::CpuOnly => "cpu-only",
            Class::OtherBits => "other-bits",
            Class::Unknown => "unknown",
        }
    }
}

/// What one allocation call declared of its range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Declared {
    pub cpu: CpuReach,
    /// The GPU access bits asked for ([`CARD_BITS`]), as they came.
    pub card_bits: u32,
}

impl Declared {
    pub fn of(protect: u32) -> Declared {
        Declared { cpu: CpuReach::of(protect), card_bits: protect & CARD_BITS }
    }

    pub fn class(self) -> Class {
        let bits = self.card_bits;
        if bits & CARD_WRITES != 0 {
            Class::GpuReadWrite
        } else if bits & CARD_READS != 0 && bits & !CARD_READS == 0 {
            Class::GpuReadOnly
        } else if bits == 0 {
            Class::CpuOnly
        } else {
            Class::OtherBits
        }
    }
}

/// The class of what may be `None` (undeclared).
pub fn class_of(declared: Option<Declared>) -> Class {
    declared.map_or(Class::Unknown, Declared::class)
}

/// One declared range, keyed by its start.
#[derive(Clone, Copy, Debug)]
struct Record {
    end: usize,
    /// Where the allocation it belongs to starts: what a release without a
    /// length names.
    allocation: usize,
    declared: Declared,
}

/// Declared ranges, none overlapping; a later declaration of a range takes
/// the place of what was declared of it before.
#[derive(Default)]
pub(crate) struct Declarations(BTreeMap<usize, Record>);

/// The block of the guards and the landings.
pub const BLOCK: usize = 64 << 10;

impl Declarations {
    /// Takes `[from, to)` out, keeping what lies on either side of it.
    fn cut(&mut self, from: usize, to: usize) {
        let before = self.0.range(..from).next_back().filter(|(_, r)| r.end > from).map(|(&s, _)| s);
        let inside: Vec<usize> = before.into_iter().chain(self.0.range(from..to).map(|(&s, _)| s)).collect();
        for start in inside {
            let Some(r) = self.0.remove(&start) else { continue };
            if start < from {
                self.0.insert(start, Record { end: from, ..r });
            }
            if r.end > to {
                self.0.insert(to, r);
            }
        }
    }

    /// The allocation `[at, at + len)` belongs to: its own (`own`), else
    /// that of what is declared at `at` (a commit inside a reservation).
    /// Returns the class declared.
    pub(crate) fn declare(&mut self, at: usize, len: usize, protect: u32, own: bool) -> Option<Class> {
        let end = at.checked_add(len).filter(|_| len > 0)?;
        let allocation = match self.0.range(..=at).next_back() {
            Some((_, r)) if !own && r.end > at => r.allocation,
            _ => at,
        };
        self.cut(at, end);
        let declared = Declared::of(protect);
        self.0.insert(at, Record { end, allocation, declared });
        Some(declared.class())
    }

    /// `[at, at + len)` was let go of; `len` 0: all of the allocation that
    /// starts at `at`.
    pub(crate) fn forget(&mut self, at: usize, len: usize) {
        if len == 0 {
            self.0.retain(|_, r| r.allocation != at);
        } else {
            self.cut(at, at.saturating_add(len));
        }
    }

    /// A record across `at` becomes two, the second from `at` on.
    fn divide(&mut self, at: usize) {
        let Some((&start, &r)) = self.0.range(..at).next_back() else { return };
        if r.end > at {
            self.0.insert(start, Record { end: at, ..r });
            self.0.insert(at, r);
        }
    }

    /// `[at, at + len)` was split off the placeholder it lay in: it is an
    /// allocation of its own, and so is what followed it of that one.
    pub(crate) fn split(&mut self, at: usize, len: usize) {
        let end = at.saturating_add(len);
        let Some(old) = self.0.range(..=at).next_back().filter(|(_, r)| r.end > at).map(|(_, r)| r.allocation) else {
            return;
        };
        self.divide(at);
        self.divide(end);
        for (&start, r) in self.0.range_mut(at..) {
            if r.allocation == old {
                r.allocation = if start < end { at } else { end };
            }
        }
    }

    /// The placeholders in `[at, at + len)` were joined into one allocation.
    pub(crate) fn join(&mut self, at: usize, len: usize) {
        for (_, r) in self.0.range_mut(at..at.saturating_add(len)) {
            r.allocation = at;
        }
    }

    /// `[at, at + len)` piece by piece, in order: each piece's bytes and
    /// what is declared of it (`None`: nothing).
    pub(crate) fn pieces(&self, at: usize, len: usize, mut each: impl FnMut(usize, Option<Declared>)) {
        let end = at.saturating_add(len);
        let mut now = at;
        let before = self.0.range(..at).next_back().filter(|(_, r)| r.end > at);
        for (&start, r) in before.into_iter().chain(self.0.range(at..end)) {
            let start = start.max(at);
            if start > now {
                each(start - now, None);
            }
            let to = r.end.min(end);
            each(to - start, Some(r.declared));
            now = to;
        }
        if end > now {
            each(end - now, None);
        }
    }

    /// How many 64 KiB blocks hold declared memory, and how many of those
    /// hold ranges of two or more classes.
    pub(crate) fn mixing(&self) -> Mixing {
        // Block -> set of the classes declared in it.
        let mut blocks: BTreeMap<usize, u8> = BTreeMap::new();
        for (&start, r) in &self.0 {
            let bit = 1u8 << r.declared.class() as u8;
            for b in start / BLOCK..r.end.div_ceil(BLOCK) {
                *blocks.entry(b).or_default() |= bit;
            }
        }
        let mut out = Mixing::default();
        for set in blocks.into_values() {
            out.blocks += 1;
            if set.count_ones() > 1 {
                out.mixed += 1;
            }
        }
        out
    }

    /// Declared bytes live now, by class.
    pub(crate) fn live(&self) -> [u64; CLASSES] {
        let mut out = [0u64; CLASSES];
        for (&start, r) in &self.0 {
            out[r.declared.class() as usize] += (r.end - start) as u64;
        }
        out
    }
}

/// See [`Declarations::mixing`].
#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) struct Mixing {
    pub blocks: u64,
    pub mixed: u64,
}

/// The record. A leaf lock: nothing else is taken while it is held, so it
/// can be taken under any other lock.
pub(crate) static DECLARED: RwLock<Declarations> = RwLock::new(Declarations(BTreeMap::new()));

/// 0 not read yet, 1 off, 2 on. Read once, at the first call.
static ON: AtomicU8 = AtomicU8::new(0);

/// Whether the record is kept and the census counts
/// (`VICTORY_ACCESS_CENSUS=1`; docs/RUNTIME-SWITCHES.md).
pub(crate) fn on() -> bool {
    match ON.load(Ordering::Relaxed) {
        0 => {
            let on = crate::switch::on("VICTORY_ACCESS_CENSUS");
            let _ = ON.compare_exchange(0, if on { 2 } else { 1 }, Ordering::Relaxed, Ordering::Relaxed);
            ON.load(Ordering::Relaxed) == 2
        }
        state => state == 2,
    }
}

/// Tests only: the record kept and the census counting.
#[doc(hidden)]
pub fn census_on_for_tests() {
    ON.store(2, Ordering::Relaxed);
}

/// `change` on `record`, if `on`; else nothing, and no lock.
fn change<R>(record: &RwLock<Declarations>, on: bool, change: impl FnOnce(&mut Declarations) -> R) -> Option<R> {
    on.then(|| change(&mut record.write().unwrap_or_else(|e| e.into_inner())))
}

/// The title asked for `[at, at + len)` with protection `protect` (the
/// console's, its GPU access bits included). `own`: the range is an
/// allocation of its own, else part of the one at `at` (a commit inside a
/// reservation).
pub fn title_memory_declared(at: usize, len: usize, protect: u32, own: bool) {
    if let Some(Some(class)) = change(&DECLARED, on(), |d| d.declare(at, len, protect, own))
        && own
    {
        census::allocated(class, len);
    }
}

/// The title let go of `[at, at + len)`; `len` 0: of the whole allocation
/// at `at`.
pub fn title_memory_undeclared(at: usize, len: usize) {
    change(&DECLARED, on(), |d| d.forget(at, len));
}

/// The title split `[at, at + len)` off the placeholder it lay in.
pub fn title_memory_split(at: usize, len: usize) {
    change(&DECLARED, on(), |d| d.split(at, len));
}

/// The title joined the placeholders in `[at, at + len)` into one.
pub fn title_memory_joined(at: usize, len: usize) {
    change(&DECLARED, on(), |d| d.join(at, len));
}

/// What is declared of `[at, at + len)`, piece by piece: start, length, and
/// the declaration (`None`: memory no allocation call declared).
pub fn declared(at: usize, len: usize) -> Vec<(usize, usize, Option<Declared>)> {
    let mut all = Vec::new();
    let mut now = at;
    DECLARED.read().unwrap_or_else(|e| e.into_inner()).pieces(at, len, |n, d| {
        all.push((now, n, d));
        now += n;
    });
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    const RW: u32 = 0x04;

    fn of(d: &Declarations, at: usize, len: usize) -> Vec<(usize, usize, Option<Declared>)> {
        let mut all = Vec::new();
        let mut now = at;
        d.pieces(at, len, |n, x| {
            all.push((now, n, x));
            now += n;
        });
        all
    }

    #[test]
    fn protections_make_their_classes() {
        let class = |p| Declared::of(p).class();
        assert_eq!(class(RW | 0x1000), Class::GpuReadOnly);
        assert_eq!(class(RW | 0x8400), Class::GpuReadOnly);
        assert_eq!(class(RW | 0x2000), Class::GpuReadWrite);
        assert_eq!(class(RW | 0x1000 | 0x2000), Class::GpuReadWrite);
        assert_eq!(class(RW | 0x1_0000), Class::GpuReadWrite);
        assert_eq!(class(RW), Class::CpuOnly);
        assert_eq!(class(0x02 | 0x400), Class::CpuOnly);
        assert_eq!(class(RW | 0x4000), Class::OtherBits);
        assert_eq!(class(RW | 0x1000 | 0x800), Class::OtherBits);
        assert_eq!(class_of(None), Class::Unknown);
    }

    #[test]
    fn a_range_over_two_allocations_is_split_and_unknown_is_unknown() {
        let mut d = Declarations::default();
        d.declare(0x1000, 0x1000, RW | 0x2000, true);
        d.declare(0x3000, 0x1000, 0x02 | 0x1000, true);
        let rw = Some(Declared { cpu: CpuReach::ReadsWrites, card_bits: 0x2000 });
        let ro = Some(Declared { cpu: CpuReach::Reads, card_bits: 0x1000 });
        assert_eq!(of(&d, 0x1800, 0x2800), [(0x1800, 0x800, rw), (0x2000, 0x1000, None), (0x3000, 0x1000, ro)]);
        assert_eq!(of(&d, 0x9000, 0x10), [(0x9000, 0x10, None)]);
    }

    /// A commit inside a reservation takes the place of what the
    /// reservation declared there and belongs to it; a release without a
    /// length forgets the whole allocation, and one with a length only its
    /// range (what stays keeps its declaration).
    #[test]
    fn insert_partial_free_and_release() {
        let mut d = Declarations::default();
        d.declare(0x10_0000, 0x10_0000, 0x01, true);
        d.declare(0x14_0000, 0x1_0000, RW | 0x2000, false);
        let none = Some(Declared { cpu: CpuReach::None, card_bits: 0 });
        let rw = Some(Declared { cpu: CpuReach::ReadsWrites, card_bits: 0x2000 });
        assert_eq!(
            of(&d, 0x13_0000, 0x3_0000),
            [(0x13_0000, 0x1_0000, none), (0x14_0000, 0x1_0000, rw), (0x15_0000, 0x1_0000, none)]
        );
        d.declare(0x18_0000, 0x1_0000, RW, true);
        d.forget(0x10_0000, 0);
        assert_eq!(of(&d, 0x10_0000, 0x7_0000), [(0x10_0000, 0x7_0000, None)]);
        assert!(of(&d, 0x18_0000, 1)[0].2.is_some());
        // Partial free: the ends stay.
        d.forget(0x18_4000, 0x4000);
        let unknown: Vec<_> = of(&d, 0x18_0000, 0x1_0000).into_iter().filter(|p| p.2.is_none()).collect();
        assert_eq!(unknown, [(0x18_4000, 0x4000, None)]);
        assert!(of(&d, 0x18_0000, 1)[0].2.is_some() && of(&d, 0x18_8000, 1)[0].2.is_some());
        // Freeing what was never declared changes nothing.
        let records = d.0.len();
        d.forget(0x40_0000, 0x1_0000);
        assert_eq!(d.0.len(), records);
    }

    #[test]
    fn split_placeholders_are_allocations_of_their_own() {
        let known = |d: &Declarations, at| of(d, at, 1)[0].2.is_some();
        let mut d = Declarations::default();
        d.declare(0x10_0000, 0x3_0000, RW | 0x1000, true);
        d.split(0x11_0000, 0x1_0000);
        d.declare(0x11_0000, 0x1_0000, RW | 0x2000, true);
        d.forget(0x12_0000, 0);
        assert!(known(&d, 0x10_0000) && known(&d, 0x11_0000) && !known(&d, 0x12_0000));
        d.forget(0x10_0000, 0);
        assert!(!known(&d, 0x10_0000) && known(&d, 0x11_ffff));
        d.declare(0x20_0000, 0x1_0000, RW, true);
        d.declare(0x21_0000, 0x1_0000, RW | 0x400, true);
        d.join(0x20_0000, 0x2_0000);
        d.forget(0x20_0000, 0);
        assert!(!known(&d, 0x20_0000) && !known(&d, 0x21_0000));
    }

    #[test]
    fn a_block_of_two_classes_is_mixed() {
        let mut d = Declarations::default();
        d.declare(0x10_0000, 0x1_0000, RW | 0x2000, true);
        d.declare(0x11_0000, 0x8000, RW | 0x2000, true);
        d.declare(0x11_8000, 0x8000, RW | 0x1000, true);
        d.declare(0x12_0000, 0x4000, RW, true);
        d.declare(0x12_4000, 0x4000, 0x02 | 0x1000, true);
        // Block 0x10 is one class; 0x11 and 0x12 hold two each.
        assert_eq!(d.mixing(), Mixing { blocks: 3, mixed: 2 });
        let live = d.live();
        assert_eq!(live[Class::GpuReadWrite as usize], 0x1_8000);
        assert_eq!(live[Class::GpuReadOnly as usize], 0xc000);
        assert_eq!(live[Class::CpuOnly as usize], 0x4000);
        // Two records of one class in one block do not mix it.
        d.declare(0x14_0000, 0x1000, RW | 0x2000, true);
        d.declare(0x14_8000, 0x1000, RW | 0x2000, true);
        assert_eq!(d.mixing(), Mixing { blocks: 4, mixed: 2 });
        // A range across two blocks puts its class in both.
        d.declare(0x15_8000, 0x1_0000, RW | 0x1000, true);
        d.declare(0x16_0000, 0x1000, RW | 0x2000, true);
        assert_eq!(d.mixing(), Mixing { blocks: 6, mixed: 3 });
    }

    /// With the switch off nothing is recorded and no lock is taken.
    #[test]
    fn off_the_record_stays_empty() {
        let record = RwLock::new(Declarations::default());
        let ran = std::cell::Cell::new(false);
        change(&record, false, |d| {
            ran.set(true);
            d.declare(0x1000, 0x1000, RW, true)
        });
        assert!(!ran.get());
        assert!(record.read().unwrap().0.is_empty());
        change(&record, true, |d| d.declare(0x1000, 0x1000, RW, true));
        assert_eq!(record.read().unwrap().0.len(), 1);
    }
}
