//! `VICTORY_RAM_IDLE`: CPU sides of copies in the card's memory that
//! nothing needs for a while give their memory back.
//!
//! A copy of title memory in the card's memory has a CPU side (ordinary
//! process memory, `VICTORY_CARD_CPU_PLAIN`) when shaders were declared to
//! write it, or when it was made with one: the bytes as they last went up,
//! which the compare after a submission and the merge of what shaders wrote
//! read. While shaders write nothing there it only mirrors what the card
//! side and title memory hold. The sweep (once a second, with nothing in
//! the air) takes the CPU side of each copy whose side was not used for
//! [`IdleRule`]'s time and frames, and that nothing outstanding names (no
//! range declared written, nothing to send, nothing in flight, no piece the
//! lazy landing holds or the card owns, no snapshot), and decommits its
//! pages: the copy then has no CPU side, as one made without
//! (`VICTORY_WINDOW_NO_CPU`, `VICTORY_BUFFER_NO_CPU`): refreshes take what
//! the title wrote straight from title memory to the card. The next
//! declared write commits the same pages again, fills them whole from title
//! memory and sends all of it up once (`Shadow::give_cpu_side`): the rebuild,
//! counted with its time.
//!
//! Not taken: copies whose card side holds bytes title memory has not
//! (shader writes to write-combined memory left on the card, copies found
//! by address whose shader writes are never brought back), and CPU sides
//! that are shared buffers instead of process memory.
//!
//! A copy whose side came back is held twice as long the next time (up to
//! sixteen times), so one written every few seconds settles with its side.

use std::sync::atomic::{AtomicU64, Ordering};

/// How long a CPU side must go unused: at least `ms` and `frames`, times
/// two for each time it was taken and came back (at most 16 times).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IdleRule {
    pub(crate) ms: u64,
    pub(crate) frames: u64,
}

impl IdleRule {
    /// The rule for a side taken and rebuilt `returns` times.
    pub(crate) fn after(self, returns: u8) -> IdleRule {
        let k = 1u64 << u32::from(returns.min(4));
        IdleRule { ms: self.ms.saturating_mul(k), frames: self.frames.saturating_mul(k) }
    }
}

/// `VICTORY_RAM_IDLE_S` seconds (30 by default, 2 to 3600) and
/// `VICTORY_RAM_IDLE_FRAMES` frames (120, 1 to 100000).
pub(crate) fn rule() -> IdleRule {
    static RULE: std::sync::OnceLock<IdleRule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| {
        let read = |name: &str, default: u64, lo: u64, hi: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default).clamp(lo, hi)
        };
        IdleRule { ms: read("VICTORY_RAM_IDLE_S", 30, 2, 3600) * 1000, frames: read("VICTORY_RAM_IDLE_FRAMES", 120, 1, 100_000) }
    })
}

/// Whether a side last used at `used` (a `crate::host::moment`) is idle at
/// `now` by `rule` (pure: the moment's high half is frames, its low half
/// tenths of a second).
pub(crate) fn idle(used: u64, now: u64, rule: IdleRule) -> bool {
    let frames = (now >> 32).saturating_sub(used >> 32);
    let tenths = (now & 0xffff_ffff).saturating_sub(used & 0xffff_ffff);
    frames >= rule.frames && tenths * 100 >= rule.ms
}

/// Why a CPU side was kept at the last pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kept {
    /// Needed within the idle rule's time and frames.
    Used = 0,
    /// A merge or landing held it, or a lock was taken.
    Busy = 1,
    /// Ranges declared written, or flights not copied back.
    Writing = 2,
    /// Bytes to go up, or a snapshot.
    ToSend = 3,
    /// Card bytes newer than title memory (lazy landing, card-owned).
    CardAhead = 4,
    /// The side holds more than a mirror (by address, write-combined).
    MoreThanMirror = 5,
}

const KEPT_N: usize = 6;

/// Of the last pass: sides kept, by [`Kept`]; and sides looked at.
static KEPT: [AtomicU64; KEPT_N + 1] = [const { AtomicU64::new(0) }; KEPT_N + 1];

/// Counts a side kept for `why`; returns 0 (bytes given back).
pub(crate) fn kept(why: Kept) -> u64 {
    KEPT[why as usize].fetch_add(1, Ordering::Relaxed);
    0
}

/// For the line: the last pass's sides kept by reason, and sides looked at.
pub(crate) fn kept_counts() -> [u64; KEPT_N + 1] {
    LAST_KEPT.each_ref().map(|n| n.load(Ordering::Relaxed))
}

static LAST_KEPT: [AtomicU64; KEPT_N + 1] = [const { AtomicU64::new(0) }; KEPT_N + 1];

/// Bytes and sides decommitted now; bytes decommitted since the start.
static NOW: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A side of `bytes` was decommitted.
pub(crate) fn taken(bytes: u64) {
    NOW[0].fetch_add(bytes, Ordering::Relaxed);
    NOW[1].fetch_add(1, Ordering::Relaxed);
    NOW[2].fetch_add(bytes, Ordering::Relaxed);
}

/// A decommitted side of `bytes` was committed again, or let go with its
/// copy.
pub(crate) fn back(bytes: u64) {
    let _ = NOW[0].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(bytes)));
    let _ = NOW[1].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(1)));
}

/// For the line: [`NOW`].
pub(crate) fn decommitted() -> [u64; 3] {
    NOW.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// From the sweep, with nothing in the air: the pass over copies in the
/// card's memory.
#[cfg(windows)]
pub(crate) fn pass() {
    if !super::idle_on() || !crate::shadow::plain_cpu_side() {
        return;
    }
    // Only with nothing in the air: no fetch or merge is to come for a
    // copy with no range declared.
    let (started, finished) = crate::host::submissions();
    if started > finished {
        return;
    }
    let now = crate::host::moment();
    let rule = rule();
    let mut took = 0u64;
    let mut sides = 0u64;
    for n in &KEPT {
        n.store(0, Ordering::Relaxed);
    }
    let copies = crate::shadow::carded_copies();
    KEPT[KEPT_N].store(copies.len() as u64, Ordering::Relaxed);
    for copy in copies {
        let n = copy.drop_idle_cpu_side(now, rule);
        if n > 0 {
            took += n;
            sides += 1;
        }
    }
    for (last, n) in LAST_KEPT.iter().zip(&KEPT) {
        last.store(n.load(Ordering::Relaxed), Ordering::Relaxed);
    }
    if sides > 0 {
        crate::host::trail(|| format!("sweep: {sides} idle CPU sides of copies decommitted ({} KiB, VICTORY_RAM_IDLE)", took >> 10));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(frame: u64, tenths: u64) -> u64 {
        (frame << 32) | tenths
    }

    #[test]
    fn idle_needs_both_time_and_frames() {
        let rule = IdleRule { ms: 30_000, frames: 120 };
        assert!(!idle(at(10, 0), at(129, 400), rule), "not enough frames");
        assert!(!idle(at(10, 0), at(500, 299), rule), "not enough time");
        assert!(idle(at(10, 0), at(130, 300), rule));
        // Never used: idle once the run is that old.
        assert!(idle(0, at(120, 300), rule));
        // A moment from later than now (another thread's) is not idle.
        assert!(!idle(at(200, 500), at(130, 300), rule));
    }

    #[test]
    fn a_side_that_came_back_waits_longer() {
        let rule = IdleRule { ms: 1000, frames: 10 };
        assert_eq!(rule.after(0), rule);
        assert_eq!(rule.after(1), IdleRule { ms: 2000, frames: 20 });
        assert_eq!(rule.after(9), IdleRule { ms: 16_000, frames: 160 });
    }

    #[test]
    fn the_books_of_what_is_decommitted() {
        let before = decommitted();
        taken(4096);
        taken(8192);
        back(4096);
        let after = decommitted();
        assert!(after[2] >= before[2] + 12288);
    }
}
