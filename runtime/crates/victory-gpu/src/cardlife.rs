//! The life of the card sides of title buffers' copies (`VICTORY_CARD_LIFE=1`).
//!
//! `VICTORY_CARD_LIFE` (read once; xseriesrecomp RUNTIME-SWITCHES style):
//! unset or `0` keeps today's rules (a copy's card side lives as long as the
//! title buffer, every one is a committed resource of its own made when the
//! copy is and released when it goes, all at the normal residency priority);
//! `1` turns on the three parts below (`VICTORY_RESIDENCY=1` turns them on
//! too, and gives the priorities of part 3 itself: `crate::usage`). The drops need the one VRAM budget
//! (`VICTORY_TEXTURES=2`, `crate::budget`), which is what asks buffers to
//! yield; the reuse and the priorities work without it.
//!
//! 1. Disposal: a card copy that nothing bound for [`crate::budget`]'s idle
//!    frames (`VICTORY_VRAM_PRIORITY_FRAMES`, 60), that only the table of
//!    title buffers holds (no list, no descriptor slot, no landing piece),
//!    with no shader writes pending and no bytes the lazy landing directory
//!    calls newer on the card than in title memory, holds nothing title
//!    memory does not: when the budget asks buffers to give up bytes, the
//!    coldest such copies are let go ([`coldest`]), after the free list
//!    below. The next use of the buffer makes a new copy, whose first
//!    refresh takes the whole buffer from title memory.
//! 2. Reuse: the card buffer of a copy that goes (dropped here, or because
//!    the title released its buffer) is kept in a free list by power-of-two
//!    size class ([`class_of`]) once nothing else holds it, and is handed to
//!    the next copy of its class that fits, only after every submission sent
//!    before it was put there has finished ([`FreeList::take`]). The list is
//!    capped by bytes ([`FREE_MOST`]), what sat in it for [`FREE_IDLE_MS`] is
//!    released, and all of it goes first when buffers have to yield. A copy
//!    on a reused buffer takes its whole buffer at its first refresh: the
//!    buffer holds the bytes of another.
//! 3. Residency priority: card sides bound in this frame or the last are
//!    `HIGH`, those idle as in 1 `LOW`, the rest `NORMAL`; free buffers
//!    `MINIMUM` ([`tier`]).
//!
//! What can go wrong: a write a shader makes outside the ranges declared as
//! written (which is never brought back to the title) is lost with a dropped
//! copy instead of staying on the card; a copy made again while the card has
//! no room stays in the PC's memory (said in the line); a reused buffer
//! larger than the copy (up to its class's top) counts its slack with the
//! copies' bytes. The line in the log: "memory, card copy life".

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Whether the switch is on (`VICTORY_CARD_LIFE=1`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_LIFE").is_some_and(|v| v == "1") || crate::usage::on())
}

/// The smallest class: a copy is at least 64 KiB.
const LEAST_SHIFT: u32 = 16;

/// The size class of a buffer of `bytes`: the power of two it rounds up to,
/// as its exponent, 64 KiB at least.
pub(crate) fn class_of(bytes: u64) -> u32 {
    let b = bytes.max(1 << LEAST_SHIFT);
    let up = b.checked_next_power_of_two().map_or(64, u64::trailing_zeros);
    up.max(LEAST_SHIFT)
}

/// The most bytes the free list keeps.
pub(crate) const FREE_MOST: u64 = 256 << 20;
/// Milliseconds a free buffer may wait for a taker before it is released.
pub(crate) const FREE_IDLE_MS: u64 = 10_000;

struct Free<T> {
    item: T,
    bytes: u64,
    class: u32,
    /// The submission that must have finished before the buffer is reused.
    after: u64,
    /// When it was put there (ms).
    since: u64,
}

/// Buffers let go, by size class, for reuse.
pub(crate) struct FreeList<T> {
    all: Vec<Free<T>>,
    bytes: u64,
}

impl<T> FreeList<T> {
    pub(crate) const fn new() -> Self {
        FreeList { all: Vec::new(), bytes: 0 }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn len(&self) -> usize {
        self.all.len()
    }

    /// Keeps `item` of `bytes` until submission `after` has finished, or
    /// gives it back when the list would go past `most` bytes with it.
    pub(crate) fn put(&mut self, item: T, bytes: u64, after: u64, now_ms: u64, most: u64) -> Result<(), T> {
        if self.bytes + bytes > most {
            return Err(item);
        }
        self.bytes += bytes;
        self.all.push(Free { item, bytes, class: class_of(bytes), after, since: now_ms });
        Ok(())
    }

    /// A buffer for `size` bytes: of its class, at least `size`, whose
    /// submissions are all done (`finished` is the newest of which all
    /// before have finished); the smallest such, the oldest of those.
    pub(crate) fn take(&mut self, size: u64, finished: u64) -> Option<(T, u64)> {
        let class = class_of(size);
        let at = self
            .all
            .iter()
            .enumerate()
            .filter(|(_, f)| f.class == class && f.bytes >= size && f.after <= finished)
            .min_by_key(|(_, f)| (f.bytes, f.since))
            .map(|(i, _)| i)?;
        let f = self.all.swap_remove(at);
        self.bytes -= f.bytes;
        Some((f.item, f.bytes))
    }

    /// What waited longer than `idle_ms`, then the oldest until the list
    /// holds at most `most` bytes: taken out, for release.
    pub(crate) fn trim(&mut self, most: u64, idle_ms: u64, now_ms: u64) -> Vec<T> {
        self.all.sort_by_key(|f| f.since);
        let mut out = Vec::new();
        let mut keep = Vec::with_capacity(self.all.len());
        let mut bytes = self.bytes;
        for f in self.all.drain(..) {
            if now_ms.saturating_sub(f.since) >= idle_ms {
                bytes -= f.bytes;
                out.push(f.item);
            } else {
                keep.push(f);
            }
        }
        let mut i = 0;
        while bytes > most && i < keep.len() {
            bytes -= keep[i].bytes;
            i += 1;
        }
        out.extend(keep.drain(..i).map(|f| f.item));
        self.all = keep;
        self.bytes = bytes;
        out
    }

    /// The oldest, until at least `want` bytes are out (all if fewer).
    pub(crate) fn release(&mut self, want: u64) -> (Vec<T>, u64) {
        self.all.sort_by_key(|f| f.since);
        let (mut n, mut got) = (0, 0);
        while got < want && n < self.all.len() {
            got += self.all[n].bytes;
            n += 1;
        }
        self.bytes -= got;
        (self.all.drain(..n).map(|f| f.item).collect(), got)
    }

    /// Each item not yet marked, marked (for a priority given once).
    pub(crate) fn each(&mut self, mut f: impl FnMut(&mut T)) {
        for e in &mut self.all {
            f(&mut e.item);
        }
    }
}

/// What the drop rules look at of a copy with a card side.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Look {
    /// The frame it was last bound in.
    pub(crate) bound: u64,
    pub(crate) bytes: u64,
    /// Held by the table alone (no list, landing piece or compare).
    pub(crate) only_table: bool,
    /// Its card buffer held by the copy alone (no descriptor slot).
    pub(crate) no_slot: bool,
    /// Shader writes declared and not yet brought back.
    pub(crate) writes_pending: bool,
    /// Bytes newer on a card side than in title memory (lazy landing).
    pub(crate) card_newer: bool,
}

/// Whether a copy may be dropped at `frame`: idle for `idle` frames, held
/// by nothing but the table, with every byte it has in title memory too.
pub(crate) fn droppable(l: &Look, frame: u64, idle: u64) -> bool {
    frame.saturating_sub(l.bound) >= idle && l.only_table && l.no_slot && !l.writes_pending && !l.card_newer
}

/// Which of the droppable `(look, key)` go to give up `want` bytes: the
/// longest unbound first, the bigger first among equals; none for 0.
pub(crate) fn coldest(all: &[(Look, usize)], frame: u64, idle: u64, want: u64) -> Vec<usize> {
    let mut can: Vec<&(Look, usize)> = all.iter().filter(|(l, _)| droppable(l, frame, idle)).collect();
    can.sort_by_key(|(l, key)| (l.bound, std::cmp::Reverse(l.bytes), *key));
    let mut out = Vec::new();
    let mut sum = 0;
    for (l, key) in can {
        if sum >= want {
            break;
        }
        sum += l.bytes;
        out.push(*key);
    }
    out
}

/// A residency priority class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tier {
    High = 1,
    Normal = 2,
    Low = 3,
}

/// The tier of a card side last bound in frame `bound`, seen at `frame`:
/// bound in this frame or the last, high; idle for `idle` frames and held
/// by nothing but its copy, low; normal otherwise.
pub(crate) fn tier(bound: u64, frame: u64, idle: u64, held: bool) -> Tier {
    let since = frame.saturating_sub(bound);
    if since <= 1 {
        Tier::High
    } else if since >= idle && !held {
        Tier::Low
    } else {
        Tier::Normal
    }
}

/// Counts since the start: copies dropped and their bytes, copies made
/// again after a drop, of them made without a card side, free-list hits
/// and misses, buffers put there, buffers released from it.
pub(crate) static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) const DROPPED: usize = 0;
pub(crate) const DROPPED_BYTES: usize = 1;
pub(crate) const REMADE: usize = 2;
pub(crate) const REMADE_OFF_CARD: usize = 3;
pub(crate) const HITS: usize = 4;
pub(crate) const MISSES: usize = 5;
pub(crate) const PUT: usize = 6;
pub(crate) const RELEASED: usize = 7;

pub(crate) fn count(which: usize, n: u64) {
    COUNTS[which].fetch_add(n, Relaxed);
}

/// Bytes of card sides by tier at the last pass: high, normal, low, free.
pub(crate) static TIER_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The line's text: the counts per second since the last line, the free
/// list now, and the bytes by priority.
pub(crate) fn line(free: (usize, u64)) -> String {
    static LAST: Mutex<Option<(u64, [u64; 8])>> = Mutex::new(None);
    let now = crate::host::now_us();
    let counts: [u64; 8] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    let (secs, d) = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let (t, was) = last.unwrap_or((0, [0; 8]));
        *last = Some((now, counts));
        ((now.saturating_sub(t)).max(1) as f64 / 1e6, std::array::from_fn::<u64, 8, _>(|i| counts[i] - was[i]))
    };
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let per = |n: u64| n as f64 / secs;
    let tiers: [u64; 4] = std::array::from_fn(|i| TIER_BYTES[i].load(Relaxed));
    format!(
        "memory, card copy life (VICTORY_CARD_LIFE=1): dropped {:.2}/s ({:.0} MB), made again {:.2}/s ({:.2}/s of them in the PC's memory); \
         free list: hits {:.1}/s, misses {:.1}/s, put {:.1}/s, released {:.1}/s, now {} buffers {:.0} MB; since the start dropped {} ({:.0} MB), \
         made again {}, hits {}, misses {}; by priority: high {:.0} MB, normal {:.0} MB, low {:.0} MB, free {:.0} MB",
        per(d[DROPPED]),
        mb(d[DROPPED_BYTES]),
        per(d[REMADE]),
        per(d[REMADE_OFF_CARD]),
        per(d[HITS]),
        per(d[MISSES]),
        per(d[PUT]),
        per(d[RELEASED]),
        free.0,
        mb(free.1),
        counts[DROPPED],
        mb(counts[DROPPED_BYTES]),
        counts[REMADE],
        counts[HITS],
        counts[MISSES],
        mb(tiers[0]),
        mb(tiers[1]),
        mb(tiers[2]),
        mb(tiers[3]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: u64 = 1 << 10;
    const M: u64 = 1 << 20;

    #[test]
    fn classes_are_powers_of_two_from_64_kib() {
        assert_eq!(class_of(0), 16);
        assert_eq!(class_of(1), 16);
        assert_eq!(class_of(64 * K), 16);
        assert_eq!(class_of(64 * K + 1), 17);
        assert_eq!(class_of(128 * K), 17);
        assert_eq!(class_of(3 * M), 22);
        assert_eq!(class_of(4 * M), 22);
        assert_eq!(class_of(1 << 30), 30);
        assert_eq!(class_of(u64::MAX), 64);
    }

    #[test]
    fn a_free_buffer_is_taken_only_when_its_submissions_are_done() {
        let mut f = FreeList::new();
        f.put("a", 64 * K, 10, 0, FREE_MOST).unwrap();
        assert!(f.take(64 * K, 9).is_none());
        assert_eq!(f.take(64 * K, 10), Some(("a", 64 * K)));
        assert_eq!(f.bytes(), 0);
        assert!(f.take(64 * K, 100).is_none());
    }

    #[test]
    fn a_take_stays_in_its_class_and_fits() {
        let mut f = FreeList::new();
        f.put("small", 64 * K, 0, 0, FREE_MOST).unwrap();
        f.put("three", 3 * M, 0, 1, FREE_MOST).unwrap();
        f.put("four", 4 * M, 0, 2, FREE_MOST).unwrap();
        // 128 KiB: class 17, nothing there (64 KiB is too small, 3 MiB another class).
        assert!(f.take(128 * K, 0).is_none());
        // 3.5 MiB: class 22; only the 4 MiB one fits.
        assert_eq!(f.take(3 * M + M / 2, 0), Some(("four", 4 * M)));
        // 2.5 MiB: class 22; the 3 MiB one.
        assert_eq!(f.take(2 * M + M / 2, 0), Some(("three", 3 * M)));
        assert_eq!(f.len(), 1);
    }

    #[test]
    fn the_smallest_fitting_then_the_oldest_is_taken() {
        let mut f = FreeList::new();
        f.put("big", 4 * M, 0, 0, FREE_MOST).unwrap();
        f.put("new", 3 * M, 0, 5, FREE_MOST).unwrap();
        f.put("old", 3 * M, 0, 1, FREE_MOST).unwrap();
        assert_eq!(f.take(3 * M, 0).map(|t| t.0), Some("old"));
        assert_eq!(f.take(3 * M, 0).map(|t| t.0), Some("new"));
        assert_eq!(f.take(3 * M, 0).map(|t| t.0), Some("big"));
    }

    #[test]
    fn the_list_keeps_no_more_than_its_cap() {
        let mut f = FreeList::new();
        assert!(f.put(1, 2 * M, 0, 0, 3 * M).is_ok());
        assert_eq!(f.put(2, 2 * M, 0, 0, 3 * M), Err(2));
        assert_eq!(f.bytes(), 2 * M);
    }

    #[test]
    fn trim_releases_the_idle_then_the_oldest_over_the_cap() {
        let mut f = FreeList::new();
        f.put(1, M, 0, 0, FREE_MOST).unwrap();
        f.put(2, M, 0, 5_000, FREE_MOST).unwrap();
        f.put(3, M, 0, 6_000, FREE_MOST).unwrap();
        f.put(4, M, 0, 7_000, FREE_MOST).unwrap();
        // At 10 s the first waited 10 s; then the cap of 2 MiB lets the second go.
        let out = f.trim(2 * M, FREE_IDLE_MS, 10_000);
        assert_eq!(out, vec![1, 2]);
        assert_eq!(f.bytes(), 2 * M);
        assert_eq!(f.len(), 2);
        assert!(f.trim(2 * M, FREE_IDLE_MS, 10_000).is_empty());
    }

    #[test]
    fn release_gives_up_the_oldest_until_the_ask_is_met() {
        let mut f = FreeList::new();
        f.put("b", M, 0, 2, FREE_MOST).unwrap();
        f.put("a", M, 0, 1, FREE_MOST).unwrap();
        f.put("c", M, 0, 3, FREE_MOST).unwrap();
        assert_eq!(f.release(M + 1), (vec!["a", "b"], 2 * M));
        assert_eq!(f.bytes(), M);
        assert_eq!(f.release(0), (vec![], 0));
        assert_eq!(f.release(u64::MAX), (vec!["c"], M));
        assert_eq!(f.bytes(), 0);
    }

    fn look(bound: u64, bytes: u64) -> Look {
        Look { bound, bytes, only_table: true, no_slot: true, writes_pending: false, card_newer: false }
    }

    #[test]
    fn only_an_idle_copy_holding_nothing_title_memory_lacks_drops() {
        let idle = 60;
        assert!(droppable(&look(0, M), 60, idle));
        assert!(!droppable(&look(1, M), 60, idle));
        assert!(!droppable(&Look { only_table: false, ..look(0, M) }, 100, idle));
        assert!(!droppable(&Look { no_slot: false, ..look(0, M) }, 100, idle));
        assert!(!droppable(&Look { writes_pending: true, ..look(0, M) }, 100, idle));
        assert!(!droppable(&Look { card_newer: true, ..look(0, M) }, 100, idle));
    }

    #[test]
    fn the_coldest_go_first_up_to_the_ask() {
        let all = vec![
            (look(30, M), 1),
            (look(10, M), 2),
            (look(10, 4 * M), 3),
            (look(95, M), 4), // not idle
            (Look { no_slot: false, ..look(0, M) }, 5),
        ];
        assert_eq!(coldest(&all, 100, 60, 3 * M), vec![3]);
        assert_eq!(coldest(&all, 100, 60, 5 * M), vec![3, 2]);
        assert_eq!(coldest(&all, 100, 60, u64::MAX), vec![3, 2, 1]);
        assert!(coldest(&all, 100, 60, 0).is_empty());
    }

    #[test]
    fn hot_copies_are_high_and_idle_ones_low() {
        assert_eq!(tier(100, 100, 60, false), Tier::High);
        assert_eq!(tier(99, 100, 60, true), Tier::High);
        assert_eq!(tier(50, 100, 60, false), Tier::Normal);
        assert_eq!(tier(40, 100, 60, false), Tier::Low);
        assert_eq!(tier(40, 100, 60, true), Tier::Normal);
    }
}
