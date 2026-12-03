//! `VICTORY_COHERENCE_CHECK=N`: every N presented frames, a sample of the
//! host copies of title memory is compared with title memory for ranges the
//! runtime has just decided hold nothing new (`Shadow::nothing_new` said
//! yes). A copy's CPU side is what the card's side is fed from, so a
//! difference that stays is a write that reached title memory without the
//! write watch or the guards noting it: the card would read old bytes.
//!
//! Title memory moves while we look, so a difference seen once is counted
//! as transient; one seen again in a later checked frame for the same
//! 64 KiB block of the same copy is persistent, and only persistent ones
//! are reported as mismatches (the log's FAIL sign). The line, once a second
//! while checks happened: `coherence check: <persistent> mismatches in
//! <blocks> blocks checked (<transient> transient); by owner: ...`, counted
//! since the start. Off (the default): one relaxed atomic load per question.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Blocks still to be sampled in the current checked frame.
static BUDGET: AtomicU64 = AtomicU64::new(0);
/// The checked frame's number (the count of frames the check has begun).
static ROUND: AtomicU64 = AtomicU64::new(0);
/// Samples taken in each checked frame.
const PER_FRAME: u64 = 64;

static BOOK: Mutex<Book> = Mutex::new(Book::new());

/// `N` of the switch: 0 when unset or not a number.
fn every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_COHERENCE_CHECK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        if n > 0 {
            tracing::info!(every = n, "coherence check: host copies against title memory every {n} frames (VICTORY_COHERENCE_CHECK)");
        }
        n
    })
}

/// A presented frame: opens a checked frame every N.
pub(crate) fn frame() {
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    let n = every();
    if n > 0 && (FRAMES.fetch_add(1, Ordering::Relaxed) + 1) % n == 0 {
        ROUND.fetch_add(1, Ordering::Relaxed);
        BUDGET.store(PER_FRAME, Ordering::Relaxed);
    }
}

/// Whether a sample is wanted now; takes one from the frame's budget.
#[inline]
pub(crate) fn take() -> bool {
    BUDGET.load(Ordering::Relaxed) > 0
        && BUDGET.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| b.checked_sub(1)).is_ok()
}

/// The result of comparing one block: `owner` names the copy.
pub(crate) fn note(owner: &str, block: (u64, usize), same: bool) {
    let round = ROUND.load(Ordering::Relaxed);
    BOOK.lock().unwrap_or_else(|e| e.into_inner()).note(owner, block, same, round);
}

/// The once-a-second line, when something was checked.
pub(crate) fn line() {
    let book = BOOK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(text) = book.text() {
        tracing::info!("{text}");
    }
}

#[derive(Default)]
pub(crate) struct Book {
    checked: u64,
    transient: u64,
    persistent: u64,
    /// By block: the round it last differed in, and in how many rounds in a row.
    differing: Option<HashMap<(u64, usize), (u64, u32)>>,
    owners: Option<BTreeMap<String, u64>>,
}

impl Book {
    pub(crate) const fn new() -> Self {
        Self { checked: 0, transient: 0, persistent: 0, differing: None, owners: None }
    }

    pub(crate) fn note(&mut self, owner: &str, block: (u64, usize), same: bool, round: u64) {
        self.checked += 1;
        let differing = self.differing.get_or_insert_with(Default::default);
        if same {
            differing.remove(&block);
            return;
        }
        let entry = differing.entry(block).or_insert((round, 0));
        if entry.1 != 0 && entry.0 == round {
            return; // the same round again: not a new sighting
        }
        entry.0 = round;
        entry.1 += 1;
        if entry.1 == 1 {
            self.transient += 1;
        } else if entry.1 == 2 {
            self.persistent += 1;
            self.transient = self.transient.saturating_sub(1);
            *self.owners.get_or_insert_with(Default::default).entry(owner.to_string()).or_insert(0) += 1;
        }
    }

    pub(crate) fn text(&self) -> Option<String> {
        if self.checked == 0 {
            return None;
        }
        let mut owners: Vec<_> = self.owners.iter().flatten().collect();
        owners.sort_by(|a, b| b.1.cmp(a.1));
        let by: Vec<String> = owners.iter().take(8).map(|(o, n)| format!("{o} x{n}")).collect();
        Some(format!(
            "coherence check: {} mismatches in {} blocks checked ({} transient); by owner: {}",
            self.persistent,
            self.checked,
            self.transient,
            if by.is_empty() { "none".to_string() } else { by.join(", ") }
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_difference_is_a_mismatch_only_when_seen_in_two_rounds() {
        let mut b = Book::new();
        b.note("copy 1", (1, 0x10000), false, 1);
        b.note("copy 1", (1, 0x10000), false, 1); // same round again: not a second sighting
        assert_eq!((b.persistent, b.transient), (0, 1));
        b.note("copy 1", (1, 0x10000), false, 2);
        assert_eq!((b.persistent, b.transient), (1, 0));
        b.note("copy 1", (1, 0x10000), false, 3); // still differing: counted once
        assert_eq!(b.persistent, 1);
        assert!(b.text().unwrap().starts_with("coherence check: 1 mismatches in 4 blocks checked (0 transient); by owner: copy 1 x1"));
    }

    #[test]
    fn a_block_found_the_same_between_starts_over() {
        let mut b = Book::new();
        b.note("c", (7, 0), false, 1);
        b.note("c", (7, 0), true, 2);
        b.note("c", (7, 0), false, 3);
        assert_eq!((b.persistent, b.transient), (0, 2));
        assert!(b.text().unwrap().contains("by owner: none"));
    }

    #[test]
    fn nothing_checked_says_nothing() {
        assert!(Book::new().text().is_none());
    }
}
