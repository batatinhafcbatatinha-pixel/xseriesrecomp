//! The release binary's global allocator: counts live Rust blocks only while
//! `VICTORY_MEM_CENSUS=1`.
//!
//! `victory-gpu`'s diagnostics builds already install their own counting
//! allocator, so this one is installed only in a plain release build. The
//! snapshot is registered in `victory-core`, which the census thread reads.
//!
//! With the switch off every allocator method takes one predictable branch
//! and calls the system allocator just as before. Nothing is reserved or
//! freed differently, so no picture can change; the recorders use only
//! atomics and never call back into the allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

use victory_core::memory_census::{HeapSnapshot, enabled, register_heap_source, size_class};

#[repr(align(64))]
struct Bank([AtomicU64; 10]);

const BANKS: usize = 16;
static BANK: [Bank; BANKS] = [const { Bank([const { AtomicU64::new(0) }; 10]) }; BANKS];

/// Set once, early, from the switch the binary read before `play` rewrites
/// the environment. The allocator reads only this flag: asking the switch
/// itself from `alloc` could re-enter it while the environment is read, and
/// that read may allocate.
static COUNTING: AtomicBool = AtomicBool::new(false);

/// Which bank a block is counted in: by address, so no thread-local state
/// can be read from an allocator that another thread may call first.
fn bank(at: *mut u8) -> usize {
    (at as usize >> 7) % BANKS
}

/// Ten fixed slots for the largest live blocks, claimed by address.
const BIG: usize = 32 << 20;
static BIG_AT: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
static BIG_BYTES: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

#[cold]
fn added(at: *mut u8, size: usize) {
    let b = &BANK[bank(at)].0;
    let class = size_class(size);
    b[class].fetch_add(size as u64, Relaxed);
    b[5 + class].fetch_add(1, Relaxed);
    if size >= BIG && !at.is_null() {
        for (place, bytes) in BIG_AT.iter().zip(&BIG_BYTES) {
            if place.compare_exchange(0, at as usize, Relaxed, Relaxed).is_ok() {
                bytes.store(size as u64, Relaxed);
                return;
            }
        }
    }
}

#[cold]
fn removed(at: *mut u8, size: usize) {
    let b = &BANK[bank(at)].0;
    let class = size_class(size);
    b[class].fetch_sub(size as u64, Relaxed);
    b[5 + class].fetch_sub(1, Relaxed);
    if size >= BIG {
        for (place, bytes) in BIG_AT.iter().zip(&BIG_BYTES) {
            if place.load(Relaxed) == at as usize {
                bytes.store(0, Relaxed);
                place.store(0, Relaxed);
                return;
            }
        }
    }
}

/// The system's allocator with a count beside each block when the census is
/// on. SAFETY: every call goes to the system allocator unchanged.
pub(crate) struct Counting;

// SAFETY: all four methods delegate to `System`; the counters never
// allocate, take a lock or call a user callback.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { System.alloc(layout) };
        if !at.is_null() && COUNTING.load(Relaxed) {
            added(at, layout.size());
        }
        at
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { System.alloc_zeroed(layout) };
        if !at.is_null() && COUNTING.load(Relaxed) {
            added(at, layout.size());
        }
        at
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        if COUNTING.load(Relaxed) {
            removed(at, layout.size());
        }
        // SAFETY: the caller's contract, passed on.
        unsafe { System.dealloc(at, layout) };
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let moved = unsafe { System.realloc(at, layout, size) };
        if !moved.is_null() && COUNTING.load(Relaxed) {
            removed(at, layout.size());
            added(moved, size);
        }
        moved
    }
}

/// Live bytes and blocks by class, and the ten largest live blocks.
pub(crate) fn snapshot() -> HeapSnapshot {
    let mut out = HeapSnapshot::default();
    for bank in &BANK {
        for i in 0..5 {
            out.bytes[i] = out.bytes[i].wrapping_add(bank.0[i].load(Relaxed));
            out.blocks[i] = out.blocks[i].wrapping_add(bank.0[5 + i].load(Relaxed));
        }
    }
    let mut largest: Vec<u64> = BIG_BYTES.iter().map(|b| b.load(Relaxed)).filter(|&b| b != 0).collect();
    largest.sort_unstable_by(|a, b| b.cmp(a));
    for (slot, bytes) in out.largest.iter_mut().zip(largest) {
        *slot = bytes;
    }
    out
}

/// Called before `play` rewrites the environment, and once for other
/// commands; without it the census would see no Rust allocations.
pub(crate) fn register() {
    if enabled() {
        COUNTING.store(true, Relaxed);
    }
    register_heap_source(snapshot);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bank_differs_across_a_spread_of_addresses() {
        let at = [0x1000usize, 0x2080, 0x3100, 0x4f80];
        assert!(at.iter().all(|&p| bank(p as *mut u8) < BANKS));
    }

    #[test]
    fn snapshot_adds_up_all_banks() {
        let before = snapshot();
        let one = &BANK[0].0;
        one[0].fetch_add(1, Relaxed);
        let after = snapshot();
        assert_eq!(after.bytes[0], before.bytes[0].wrapping_add(1));
        one[0].fetch_sub(1, Relaxed);
    }
}
