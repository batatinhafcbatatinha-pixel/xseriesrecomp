//! What a shader-written declaration really changed in earlier landings,
//! by 64 KiB pieces (`VICTORY_WRITTEN_MASK`, off by default).
//!
//! Declarations of shader writes are deliberately broad: one of them covers
//! a whole address range a shader can reach through a view. A CPU step whose
//! read falls in such a range stands on the submitting thread until the
//! flights that declared it land, even when they change none of the bytes it
//! reads. This module remembers, for every piece of a landing's declaration
//! that the card compared, whether it really changed in that landing.
//!
//! A read waits unless every piece it touches has been compared in at least
//! `VICTORY_WRITTEN_MASK` landings (eight when the switch is just `1`) and
//! was unchanged in all of them. A piece that changes after being quiet is
//! counted and becomes blocking from then on.
//!
//! What can go wrong: a shader writes a byte it has not written in the last
//! eight landings, and a CPU step reads that byte without waiting, getting
//! the value from before the flight. The switch exists to measure how often
//! that happens; it is not safe on its own for every title.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// The piece size of a declaration's compare, in bytes.
pub(super) const PIECE: usize = 64 << 10;

/// Since the last frame line: reads let through, reads that waited, pieces
/// that changed after being quiet, and fills re-staged after such a piece.
pub(super) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Reads let through since the last check in [`Host::submit`](super::Host::submit).
/// A later landing can make one of their pieces blocking again; those fills
/// are re-staged, before any list of the submission has gone to the card.
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// How many unchanged landings make a piece quiet. `None`: the switch is off.
pub(super) fn landings() -> Option<u8> {
    static N: OnceLock<Option<u8>> = OnceLock::new();
    *N.get_or_init(|| {
        match std::env::var_os("VICTORY_WRITTEN_MASK") {
            None => None,
            Some(v) if v == "1" || v.is_empty() => Some(8),
            Some(v) => v.to_str().and_then(|v| v.parse::<u8>().ok()).filter(|&n| n > 0),
        }
        .map(|n| n.min(32))
    })
}

/// The recent compares of one piece. Bits are landings, newest first, set
/// when the card really changed the piece. `seen` counts the landings seen
/// so far, up to the width of `bits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct History {
    landing: u64,
    seen: u8,
    bits: u32,
}

impl Default for History {
    fn default() -> Self {
        Self { landing: u64::MAX, seen: 0, bits: 0 }
    }
}

impl History {
    /// Adds one landing's result for a piece. If the same landing is named
    /// twice (two declarations of one piece), the changes are joined in the
    /// same bit instead of shifting an earlier one away. Returns whether the
    /// piece had been quiet and is now written.
    fn observe(&mut self, landing: u64, changed: bool, need: u8) -> bool {
        let was_quiet = self.quiet(need);
        if self.landing != landing {
            let keep = if need >= 32 { u32::MAX } else { (1u32 << need) - 1 };
            self.bits = (self.bits << 1) & keep;
            self.seen = self.seen.saturating_add(1).min(32);
            self.landing = landing;
        }
        if changed {
            self.bits |= 1;
        }
        was_quiet && changed
    }

    /// Whether this piece may be skipped: seen in enough landings, unchanged
    /// in every one of them.
    fn quiet(&self, need: u8) -> bool {
        self.seen >= need && self.bits == 0
    }
}

/// One piece in a host copy, by its copy and its place in it. The absolute
/// piece is kept too: a CPU read knows only the address, not the copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    copy: usize,
    piece: usize,
}

#[derive(Default)]
struct Masks {
    by_key: HashMap<Key, History>,
    by_address: HashMap<usize, Vec<Key>>,
}

impl Masks {
    /// Records what one landing really did to a piece of a declaration.
    fn observe(&mut self, copy: usize, piece: usize, address: usize, landing: u64, changed: bool) -> bool {
        let key = Key { copy, piece };
        let need = landings().unwrap_or(8);
        let surprise = self.by_key.entry(key).or_default().observe(landing, changed, need);
        if let Some(keys) = self.by_address.get_mut(&address) {
            if !keys.contains(&key) {
                keys.push(key);
            }
        } else {
            self.by_address.insert(address, vec![key]);
        }
        surprise
    }

    /// Whether every piece a read touches is known quiet. A piece no landing
    /// has compared, or one that changed recently, keeps the old wait.
    fn quiet(&self, from: usize, to: usize, need: u8) -> bool {
        if from >= to {
            return true;
        }
        (from / PIECE..to.div_ceil(PIECE)).all(|p| {
            let address = p * PIECE;
            self.by_address.get(&address).is_some_and(|keys| {
                !keys.is_empty() && keys.iter().all(|k| self.by_key.get(k).is_some_and(|h| h.quiet(need)))
            })
        })
    }
}

static MASKS: std::sync::LazyLock<Mutex<Masks>> =
    std::sync::LazyLock::new(|| Mutex::new(Masks::default()));

/// Whether a CPU read of `[from, to)` may skip the wait for flights.
pub(super) fn quiet(from: usize, to: usize) -> bool {
    let Some(need) = landings() else {
        return false;
    };
    let quiet = MASKS.lock().unwrap_or_else(|e| e.into_inner()).quiet(from, to, need);
    if quiet {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        SKIPPED.fetch_add(1, Ordering::Relaxed);
    } else {
        STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    quiet
}

/// The reads let through since the last call, for the re-stage check in
/// [`Host::submit`](super::Host::submit).
pub(super) fn take_skipped() -> u64 {
    SKIPPED.swap(0, Ordering::Relaxed)
}

/// Records one piece of a landing's declaration. `address` is the piece's
/// first byte in title memory; `changed` says whether it really differed.
pub(super) fn observe(copy: usize, piece: usize, address: usize, landing: u64, changed: bool) {
    let surprise = MASKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .observe(copy, piece, address, landing, changed);
    if surprise {
        STATS[2].fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet(masks: &Masks, from: usize, to: usize) -> bool {
        masks.quiet(from, to, 8)
    }

    #[test]
    fn eight_unchanged_landings_make_a_piece_quiet() {
        let mut masks = Masks::default();
        for landing in 0..8 {
            assert!(!quiet(&masks,0, 1));
            assert!(!masks.observe(7, 3, PIECE * 3, landing, false));
        }
        assert!(quiet(&masks, PIECE * 3, PIECE * 3 + 1));
        assert!(quiet(&masks,PIECE * 3, PIECE * 3 + 1));
        // A piece next to it was never compared, so a spanning read waits.
        assert!(!quiet(&masks,0, PIECE * 3 + 1));
    }

    #[test]
    fn a_change_after_quiet_is_counted_and_blocks_again() {
        let mut masks = Masks::default();
        for landing in 0..8 {
            assert!(!masks.observe(7, 3, PIECE * 3, landing, false));
        }
        assert!(masks.observe(7, 3, PIECE * 3, 8, true));
        assert!(!quiet(&masks,PIECE * 3, PIECE * 3 + 1));
        for landing in 9..17 {
            assert!(!masks.observe(7, 3, PIECE * 3, landing, false));
        }
        assert!(quiet(&masks,PIECE * 3, PIECE * 3 + 1));
    }

    #[test]
    fn two_declarations_of_one_piece_in_one_landing_join() {
        let mut masks = Masks::default();
        for landing in 0..8 {
            masks.observe(7, 3, PIECE * 3, landing, false);
            masks.observe(9, 3, PIECE * 3, landing, false);
        }
        assert!(quiet(&masks,PIECE * 3, PIECE * 3 + 1));
        assert!(masks.observe(7, 3, PIECE * 3, 8, true));
        assert!(!quiet(&masks, PIECE * 3, PIECE * 3 + 1));
    }
}
