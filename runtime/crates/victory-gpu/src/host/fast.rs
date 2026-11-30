//! A cheaper claim order for the front pass ([`Batch::refresh_front`]), with
//! `VICTORY_FRONT_FAST=1` ([`on`]; off by default, and off the pass is
//! today's: the same items, in the same order, claimed one at a time).
//!
//! On, only the order the items are claimed in changes; every item stays
//! independent of the others and all are joined before the steps (or where
//! they first need them, with `VICTORY_REFRESH_JOIN=late`):
//! - **longest first**: the items likely to be long are claimed first, the
//!   longest of them first, one item a claim: a copy of [`LONG`] bytes or
//!   more (by its span's length), a texture likely to be read
//!   (`Staging::likely_read`: told without asking anything);
//! - **the rest in blocks**: the checks and short copies after them, claimed
//!   [`BLOCK`] at a time at most (fewer in a small pass, so that every
//!   thread still has some).
//!
//! [`line`], with the frame-rate line, counts the passes with the switch on:
//! items, claims, and how many were claimed long-first.
//!
//! Ported from the Whiplash NVIDIA fork (GPL-3.0): `host/fast.rs`.

use std::sync::atomic::{AtomicU64, Ordering};

/// A copy's span of this many bytes or more is a long item: as much as the
/// copy's own refresh spreads over threads (`crate::shadow`'s `WIDE_JOB`).
pub(super) const LONG: usize = 1 << 20;

/// The most items of the rest one claim takes.
pub(super) const BLOCK: usize = 64;

/// Whether the front pass claims its items long-first (`VICTORY_FRONT_FAST=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRONT_FAST").is_some_and(|v| v == "1"))
}

/// A copy's item's weight: its span's bytes if long, else 0 (the rest).
pub(super) fn span_weight(from: usize, to: usize) -> u64 {
    let len = to.saturating_sub(from);
    if len >= LONG { len as u64 } else { 0 }
}

/// The order a fast pass claims its items in.
#[derive(Debug)]
pub(super) struct Plan {
    /// The items: the long ones first, longest first (equal ones in their
    /// order), then the rest in their order.
    pub(super) order: Vec<usize>,
    /// How many are long: claimed one each.
    pub(super) long: usize,
    /// The rest, this many a claim at most.
    pub(super) block: usize,
}

impl Plan {
    /// For items of `weights` (0: of the rest), claimed by `threads`.
    pub(super) fn new(weights: impl Iterator<Item = u64>, threads: usize) -> Plan {
        let (mut long, mut rest) = (Vec::new(), Vec::new());
        for (i, w) in weights.enumerate() {
            if w > 0 {
                long.push((w, i));
            } else {
                rest.push(i);
            }
        }
        // (Stable: equal weights stay in their order.)
        long.sort_by_key(|a| std::cmp::Reverse(a.0));
        let block = block_for(rest.len(), threads);
        Plan::with_block(long.into_iter().map(|(_, i)| i).collect(), rest, block)
    }

    /// `long` (in claim order) then `rest`, `block` a claim.
    pub(super) fn with_block(long: Vec<usize>, rest: Vec<usize>, block: usize) -> Plan {
        let n = long.len();
        let mut order = long;
        order.extend(rest);
        Plan { order, long: n, block: block.max(1) }
    }

    /// How many claims take all the items.
    pub(super) fn claims(&self) -> usize {
        self.long + (self.order.len() - self.long).div_ceil(self.block)
    }

    /// The items of claim `c` (under [`Plan::claims`]).
    pub(super) fn claim(&self, c: usize) -> &[usize] {
        if c < self.long {
            return &self.order[c..c + 1];
        }
        let from = self.long + (c - self.long) * self.block;
        &self.order[from..(from + self.block).min(self.order.len())]
    }
}

/// The rest's items a claim: [`BLOCK`], or fewer so that each of `threads`
/// has about eight claims of a small pass.
pub(super) fn block_for(rest: usize, threads: usize) -> usize {
    (rest / (threads.max(1) * 8)).clamp(1, BLOCK)
}

/// Calls `work` with every item of `plan`, the next claim to whichever
/// thread is free (`spin_us`: this thread spins that long for the helpers
/// before it sleeps; 0: as `crate::shadow::wide_each` does).
pub(super) fn run(plan: Plan, spin_us: u64, work: impl Fn(usize) + Send + Sync + 'static) {
    let plan = std::sync::Arc::new(plan);
    let claims = plan.claims();
    let each = move |c: usize| {
        for &i in plan.claim(c) {
            work(i);
        }
    };
    if spin_us == 0 {
        crate::shadow::wide_each(claims, each);
    } else {
        crate::shadow::wide_each_spinning(claims, spin_us, each);
    }
}

/// Since the last frame-rate line: the passes claimed long-first, their
/// items, claims and long items.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A front pass with the switch on claimed `items` in `claims`, `long` first.
pub(super) fn count(items: usize, claims: usize, long: usize) {
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    COUNT[1].fetch_add(items as u64, Ordering::Relaxed);
    COUNT[2].fetch_add(claims as u64, Ordering::Relaxed);
    COUNT[3].fetch_add(long as u64, Ordering::Relaxed);
}

/// The count's line, per frame, with the frame-rate line.
pub(super) fn line(frames: f64) {
    let n: [u64; 4] = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed));
    if n[0] == 0 {
        return;
    }
    let per = |i: usize| n[i] as f64 / frames;
    tracing::info!(
        "the front pass claimed long-first, per frame (VICTORY_FRONT_FAST=1, a count): {:.1} passes, {:.0} items in {:.0} claims, \
         {:.1} of them long items claimed first",
        per(0),
        per(1),
        per(2),
        per(3),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn long_items_first_longest_first_then_blocks() {
        // Items 1, 3 and 4 are long (4 longest, then 1, then 3: equal ones in
        // their order); the rest follow in their order.
        let weights = [0u64, 5, 0, 5, 9, 0, 0, 0];
        let plan = Plan::new(weights.into_iter(), 1);
        assert_eq!(plan.long, 3);
        assert_eq!(plan.order, vec![4, 1, 3, 0, 2, 5, 6, 7]);
        // One long item a claim.
        assert_eq!(plan.claim(0), &[4]);
        assert_eq!(plan.claim(1), &[1]);
        assert_eq!(plan.claim(2), &[3]);
        let plan = Plan::with_block(vec![4, 1, 3], vec![0, 2, 5, 6, 7], 2);
        assert_eq!(plan.claims(), 3 + 3);
        assert_eq!(plan.claim(3), &[0, 2]);
        assert_eq!(plan.claim(4), &[5, 6]);
        assert_eq!(plan.claim(5), &[7]);
    }

    #[test]
    fn blocks_are_capped_and_a_small_pass_keeps_every_thread_busy() {
        assert_eq!(block_for(10_000, 4), BLOCK);
        assert_eq!(block_for(100, 4), 3);
        assert_eq!(block_for(3, 4), 1);
        assert_eq!(block_for(0, 4), 1);
    }

    #[test]
    fn the_weight_of_a_span() {
        assert_eq!(span_weight(0, LONG - 1), 0);
        assert_eq!(span_weight(10, 10 + LONG), LONG as u64);
        assert_eq!(span_weight(10, 5), 0);
    }

    #[test]
    fn every_item_runs_exactly_once_and_long_ones_are_taken_first() {
        for n in [0usize, 1, 2, 9, 1000] {
            // Every fifth item is long, longer the later it is.
            let weights: Vec<u64> = (0..n).map(|i| if i % 5 == 0 { 100 + i as u64 } else { 0 }).collect();
            let plan = Plan::new(weights.into_iter(), crate::shadow::helpers() + 1);
            let first: Vec<usize> = plan.order.iter().take(plan.long).copied().collect();
            assert!(first.windows(2).all(|w| w[0] > w[1]), "longest first");
            let runs: Arc<Vec<AtomicUsize>> = Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
            let seen = runs.clone();
            run(plan, 0, move |i| {
                seen[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(runs.iter().all(|r| r.load(Ordering::Relaxed) == 1), "{n} items, each once");
        }
    }
}
