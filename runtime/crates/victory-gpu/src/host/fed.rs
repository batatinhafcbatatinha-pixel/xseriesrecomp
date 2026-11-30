//! Keeping the card fed (`VICTORY_SUBMIT`), and the counters that say where
//! it went hungry.
//!
//! `VICTORY_SUBMIT=2` (default 1, the pipeline as it was):
//!
//! - a list of ours run "synchronously" from a recording thread
//!   (`Host::execute_sync_internal`: the decoration bake's texture uploads,
//!   the upscaler's probe) is sent as a flight right behind what is in the
//!   air, and only its own fence value is waited for, by the calling thread,
//!   outside the submission lock. Before, the submission lock was taken,
//!   every flight was settled (the card drained and everything landed), and
//!   the list ran alone with the lock held: the thread that submits for the
//!   title stood all that time, and so did the card after it. What the
//!   caller relies on is unchanged: when the call returns, the card has run
//!   the list and everything sent before it (one queue, in order).
//! - publishing bake slots with nothing recorded waits for the card to reach
//!   what was sent, not for every flight to land: the slots are descriptors
//!   the card reads, nothing of title memory.
//! - `CARD_WORK` is held by `Host::card_before` only while it takes its lists
//!   and reserves its result slots ([`Slots`]), not while it records the
//!   sends, the hash passes and the compare (about 30 ms a frame in run 521
//!   during which the landing thread could not finish a flight).
//!
//! The critical path of one submission on the submitting thread (the order
//! of `Host::submit`, with the frame line's names), and what of it could run
//! while the card runs the one before (it does today, with flights, as long
//! as nothing waits): steps given to the card, waiting for flights it reads
//! from, the heaps' records (begun beside), the sweep, asking the write
//! watch, title bytes under flights' writes, refreshes and the lists' steps,
//! the last refreshes, snapshots, copies in the card's memory (sends, hash
//! passes, compare), waiting for the heaps' records, sending. Every step up
//! to the sending reads or writes per-copy state the next submission's
//! steps read too ("one submission at a time from preparation to
//! copy-back"), so two submissions are never prepared at once; what can be
//! moved is waits (above) and the time others wait for its locks. Which
//! stage the card ran dry in is on the frame line [`line`] prints.
//!
//! `VICTORY_SUBMIT=3` (with all of 2): nothing runs outside the submission
//! on the copies it refreshes (refreshes begun at a list's close held the
//! copies' locks the submission then waited for: 634 ms a frame against
//! 135.5). What moves is reading: a list's close notes, per copy, the span
//! of what its steps refresh, and the submission joins those notes instead
//! of walking every step of its lists (`Batch::copy_spans`, the "finding what
//! to ask" of the asking); and a flush's look for copies with nothing new,
//! one pass on the submitting thread with `VICTORY_LEAN_FLUSH` (10.8 ms a
//! frame in run 521, 26,539 copies), is spread over the kept threads when a
//! flush has more than 512 copies (`drop_current`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

/// `VICTORY_SUBMIT`: 1 (default), 2 or 3.
pub(crate) fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| level_of(std::env::var("VICTORY_SUBMIT").ok().as_deref()))
}

fn level_of(setting: Option<&str>) -> u8 {
    match setting.map(str::trim) {
        Some("2") => 2,
        Some("3") => 3,
        _ => 1,
    }
}

/// Whether `VICTORY_SUBMIT=2` is on.
pub(crate) fn on() -> bool {
    level() >= 2
}

/// The stages of the submitting thread the card's idle time is put to.
pub(crate) const STAGES: [&str; 13] = [
    "outside a submission",
    "steps given to the card",
    "waiting for flights it reads from",
    "the heaps' records and the sweep",
    "asking the write watch and title bytes under flights",
    "refreshes and the lists' steps",
    "the last refreshes",
    "snapshots",
    "copies in the card's memory",
    "waiting for the heaps' records",
    "sending",
    "after the sending (noting, settling, landed lists)",
    "a synchronous submission's wait and copy-back",
];

/// Lists of ours a recording thread waited for by their own fence
/// (`VICTORY_SUBMIT=2`, `Host::execute_sync_internal`): microseconds, times.
static OWN_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A recording thread waited for a list of ours from `since` until now.
pub(crate) fn own_waited(since: std::time::Instant) {
    OWN_WAITS[0].fetch_add(since.elapsed().as_micros() as u64, Relaxed);
    OWN_WAITS[1].fetch_add(1, Relaxed);
}

static STAGE: AtomicU64 = AtomicU64::new(0);
static STAGE_SINCE: AtomicU64 = AtomicU64::new(0);
/// Since when the card has nothing of ours queued (plus one; 0: it has).
static IDLE_SINCE: AtomicU64 = AtomicU64::new(0);
/// Microseconds of the card's idle time by [`STAGES`].
static IDLE_BY: [AtomicU64; STAGES.len()] = [const { AtomicU64::new(0) }; STAGES.len()];

/// The microseconds of an idle stretch begun at `idle` (plus one, 0: none)
/// inside a stage begun at `since`, up to `now`.
fn overlap(since: u64, idle: u64, now: u64) -> u64 {
    if idle == 0 {
        return 0;
    }
    now.saturating_sub(since.max(idle - 1))
}

fn credit(stage: u64, since: u64, now: u64) {
    let us = overlap(since, IDLE_SINCE.load(Relaxed), now);
    if us > 0 {
        IDLE_BY[(stage as usize).min(STAGES.len() - 1)].fetch_add(us, Relaxed);
    }
}

/// The submitting thread enters stage `new` of [`STAGES`].
pub(crate) fn stage(new: usize) {
    let now = super::now_us();
    let old = STAGE.swap(new as u64, Relaxed);
    let since = STAGE_SINCE.swap(now, Relaxed);
    credit(old, since, now);
}

/// The card's clock saw the card reach the last of our signals.
pub(crate) fn went_idle() {
    IDLE_SINCE.store(super::now_us() + 1, Relaxed);
}

/// Lists of ours went to the queue: an idle stretch ends.
pub(crate) fn busy_again() {
    let now = super::now_us();
    credit(STAGE.load(Relaxed), STAGE_SINCE.load(Relaxed), now);
    IDLE_SINCE.store(0, Relaxed);
}

/// The locks whose waits are counted ([`waited`]).
pub(crate) const LOCKS: [&str; 6] = [
    "queue order, by the card sends",
    "queue order, by the landing fetch",
    "card work, by the card sends",
    "card work, by a plan done",
    "card work, by a landing",
    "card work, by a merge after a synchronous submission",
];
/// Per lock of [`LOCKS`]: microseconds waited, times taken.
static WAITED: [[AtomicU64; 2]; LOCKS.len()] = [const { [const { AtomicU64::new(0) }; 2] }; LOCKS.len()];

/// Takes `lock`, counting the wait under `which` of [`LOCKS`].
pub(crate) fn lock<T>(which: usize, lock: &'static std::sync::Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    let began = std::time::Instant::now();
    let guard = match lock.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => lock.lock().unwrap_or_else(|e| e.into_inner()),
    };
    WAITED[which][0].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    WAITED[which][1].fetch_add(1, Relaxed);
    guard
}

/// The frame line: the card's idle time by stage, and the lock waits.
pub(crate) fn line(frames: f64) {
    let idle: Vec<String> = STAGES
        .iter()
        .zip(&IDLE_BY)
        .map(|(name, us)| (name, us.swap(0, Relaxed) as f64 / 1000.0 / frames))
        .filter(|(_, ms)| *ms >= 0.05)
        .map(|(name, ms)| format!("{ms:.1} {name}"))
        .collect();
    let locks: Vec<String> = LOCKS
        .iter()
        .zip(&WAITED)
        .map(|(name, [us, n])| (name, us.swap(0, Relaxed) as f64 / 1000.0 / frames, n.swap(0, Relaxed) as f64 / frames))
        .filter(|(_, _, n)| *n > 0.0)
        .map(|(name, ms, n)| format!("{ms:.2} ms in {n:.0} for {name}"))
        .collect();
    let [own_us, own_n] = [0, 1].map(|i| OWN_WAITS[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "the card idle per frame by what the submitting thread was doing (VICTORY_SUBMIT={}): {}; lock waits per frame: {};          lists of ours waited for by their own fence: {own_n:.1}, {:.2} ms",
        level(),
        if idle.is_empty() { "none".into() } else { idle.join(", ") },
        if locks.is_empty() { "none".into() } else { locks.join(", ") },
        own_us / 1000.0,
    );
    if let Some(noted) = super::noted_line(frames) {
        tracing::info!("{noted}");
    }
}

/// The compare's result slots ([`super::CardWork`]): dwords taken by plans
/// whose results were not read yet, and the plans out. A plan reserves its
/// slots and counts itself out in one step under the lock, so that a plan
/// done meanwhile (which starts the area again once none is out) can never
/// give back slots a plan still being recorded was handed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Slots {
    pub(crate) taken: u32,
    pub(crate) out: u32,
}

impl Slots {
    /// Reserves the slots for spans of `pieces` each that want a compare,
    /// in order, from `taken` on, as long as they fit in `capacity` dwords.
    /// Each span gets where its results would begin and whether it is
    /// compared (a span that does not want one, or does not fit, takes no
    /// slot). The plan is out from here on.
    pub(crate) fn reserve(&mut self, spans: &[(u32, bool)], capacity: u64) -> Vec<(u32, bool)> {
        let mut at = self.taken;
        let ats = spans
            .iter()
            .map(|&(n, wants)| {
                let compared = wants && (u64::from(at) + u64::from(n)) * 4 <= capacity;
                let first = at;
                if compared {
                    at += n;
                }
                (first, compared)
            })
            .collect();
        self.taken = at;
        self.out += 1;
        ats
    }

    /// A plan's submission ran and its results were read: with `relay` the
    /// area starts again only when no plan is out; without it at once
    /// (nothing else is in the air then).
    pub(crate) fn done(&mut self, relay: bool) {
        self.out = self.out.saturating_sub(1);
        if !relay || self.out == 0 {
            self.taken = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_it_says_2() {
        assert_eq!(level_of(None), 1);
        assert_eq!(level_of(Some("1")), 1);
        assert_eq!(level_of(Some("0")), 1);
        assert_eq!(level_of(Some(" 2 ")), 2);
        assert_eq!(level_of(Some("3")), 3);
        assert_eq!(level_of(Some("4")), 1);
    }

    #[test]
    fn idle_time_goes_to_the_stage_it_overlaps() {
        // Not idle: nothing.
        assert_eq!(overlap(100, 0, 200), 0);
        // Idle since before the stage: the whole stage.
        assert_eq!(overlap(100, 51, 200), 100);
        // Idle since inside the stage: from then on.
        assert_eq!(overlap(100, 151, 200), 50);
        // A clock read a little behind: never negative.
        assert_eq!(overlap(300, 51, 200), 0);
    }

    #[test]
    fn slots_are_reserved_in_order_and_only_while_they_fit() {
        let mut slots = Slots::default();
        // Capacity in bytes: 12 dwords.
        let got = slots.reserve(&[(4, true), (4, false), (4, true), (10, true), (1, true)], 48);
        assert_eq!(got, vec![(0, true), (4, false), (4, true), (8, false), (8, true)]);
        assert_eq!(slots, Slots { taken: 9, out: 1 });
        // A second plan behind the first.
        assert_eq!(slots.reserve(&[(3, true), (1, true)], 48), vec![(9, true), (12, false)]);
        assert_eq!(slots, Slots { taken: 12, out: 2 });
    }

    #[test]
    fn the_area_starts_again_only_when_no_plan_is_out_with_the_relay() {
        let mut slots = Slots::default();
        slots.reserve(&[(5, true)], 400);
        slots.reserve(&[(5, true)], 400);
        slots.done(true);
        // The second plan's slots are still to be read.
        assert_eq!(slots, Slots { taken: 10, out: 1 });
        // A plan reserved while the first was done goes behind, not over it.
        assert_eq!(slots.reserve(&[(2, true)], 400), vec![(10, true)]);
        slots.done(true);
        slots.done(true);
        assert_eq!(slots, Slots { taken: 0, out: 0 });
        // Without the relay a plan done starts the area again.
        slots.reserve(&[(5, true)], 400);
        slots.done(false);
        assert_eq!(slots, Slots::default());
    }
}
