//! Counters shared by the release binary and the graphics runtime for
//! `VICTORY_MEM_CENSUS=1`.
//!
//! Only the process's own Rust allocations and its explicit virtual commits
//! are counted here; graphics resources and the title's addresses are counted
//! in the runtime's census. Everything is incremented by atomics and read on
//! a five-second thread, so these are samples, not an atomic snapshot.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// `VICTORY_MEM_CENSUS=1` starts counting Rust allocations and virtual
/// commits. OFF by default: every recorder then takes one predictable branch
/// and does no work. Read once, before the play command rewrites the
/// environment. No picture can change: nothing is allocated, reserved or
/// freed by these counters; only a five-second report reads them.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEM_CENSUS").is_some_and(|v| v == "1"))
}

/// Live bytes and blocks in the five size classes (under 4 KiB, to 64 KiB,
/// to 1 MiB, to 16 MiB, larger), and the ten largest live blocks' sizes.
#[derive(Clone, Copy, Default)]
pub struct HeapSnapshot {
    pub bytes: [u64; 5],
    pub blocks: [u64; 5],
    pub largest: [u64; 10],
}

/// The class of a live Rust block of `size` bytes in [`HeapSnapshot`].
pub fn size_class(size: usize) -> usize {
    match size {
        0..0x1000 => 0,
        0x1000..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        0x10_0000..0x100_0000 => 3,
        _ => 4,
    }
}

static HEAP_SOURCE: OnceLock<fn() -> HeapSnapshot> = OnceLock::new();

/// The binary's global allocator supplies its snapshot; a second call keeps
/// the first source.
pub fn register_heap_source(source: fn() -> HeapSnapshot) {
    let _ = HEAP_SOURCE.set(source);
}

/// Live Rust allocations as the binary's allocator sees them. Zero when no
/// source was registered (a library-only process, or the switch is off).
pub fn heap_snapshot() -> HeapSnapshot {
    HEAP_SOURCE.get().map_or_else(HeapSnapshot::default, |source| source())
}

/// Call-site classes of virtual commits made by this code (not by the title).
pub const COMMIT_CLASSES: [&str; 8] = [
    "title_addresses",
    "guarded_upload_arenas",
    "shadow_plain_cpu_sides",
    "progress_board",
    "inplace_probes",
    "loader_stubs",
    "loader_tls",
    "other",
];

static COMMITTED: [AtomicU64; COMMIT_CLASSES.len()] = [const { AtomicU64::new(0) }; COMMIT_CLASSES.len()];

/// A commit of `bytes` by call-site class `class` (`made`, or a release).
/// An unknown class is ignored. Drivers' own commits are not visible here.
pub fn note_commit(class: usize, bytes: u64, made: bool) {
    if !enabled() || class >= COMMITTED.len() {
        return;
    }
    let counter = &COMMITTED[class];
    if made {
        counter.fetch_add(bytes, Relaxed);
    } else {
        // A block made before the census was read can be released while it
        // is on; never let that show as an absurd live total.
        let _ = counter.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(bytes)));
    }
}

/// As [`note_commit`], for memory whose base address is known: the title's
/// virtual allocator can commit a region in steps and free it with a size of
/// zero (`MEM_RELEASE`), so the bytes are remembered by address and the right
/// amount is subtracted whatever the release says.
static COMMIT_AT: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

pub fn note_commit_at(class: usize, at: usize, bytes: u64, made: bool) {
    if !enabled() || class >= COMMITTED.len() || at == 0 {
        return;
    }
    let mut map = COMMIT_AT.lock().unwrap_or_else(|e| e.into_inner());
    let old = if made { map.insert(at, bytes).unwrap_or(0) } else { map.remove(&at).unwrap_or(0) };
    let counter = &COMMITTED[class];
    if made {
        if bytes >= old {
            counter.fetch_add(bytes - old, Relaxed);
        } else {
            let _ = counter.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(old - bytes)));
        }
    } else if old != 0 {
        let _ = counter.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(old)));
    }
}

/// Live bytes committed by each call-site class, in [`COMMIT_CLASSES`] order.
pub fn commit_snapshot() -> [u64; COMMIT_CLASSES.len()] {
    std::array::from_fn(|i| COMMITTED[i].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes_have_the_documented_edges() {
        assert_eq!([0usize, 4095, 4096].map(size_class), [0, 0, 1]);
        assert_eq!([65535usize, 65536, (1 << 20) - 1].map(size_class), [1, 2, 2]);
        assert_eq!([1usize << 20, (1 << 24) - 1, 1 << 24].map(size_class), [3, 3, 4]);
        assert_eq!([(1usize << 24) + 1, usize::MAX].map(size_class), [4, 4]);
    }

    // One test turns the switch on before the first read of the OnceLock, so
    // the two assertions cannot race over who initialised it.
    #[test]
    fn commits_balance_and_are_tracked_by_base_address() {
        // SAFETY: no other thread in this test binary reads the environment.
        unsafe { std::env::set_var("VICTORY_MEM_CENSUS", "1") };
        assert!(enabled());

        let before = commit_snapshot()[7];
        note_commit(7, 4096, true);
        note_commit(7, 4096, false);
        note_commit(COMMIT_CLASSES.len(), 4096, true);
        assert_eq!(commit_snapshot()[7], before);

        let before = commit_snapshot()[2];
        let at = 0x7f00_0000;
        note_commit_at(2, at, 4096, true);
        assert_eq!(commit_snapshot()[2], before + 4096);
        note_commit_at(2, at, 8192, true); // the same region committed further
        assert_eq!(commit_snapshot()[2], before + 8192);
        note_commit_at(2, at, 0, false); // MEM_RELEASE passes a zero size
        assert_eq!(commit_snapshot()[2], before);
    }
}
