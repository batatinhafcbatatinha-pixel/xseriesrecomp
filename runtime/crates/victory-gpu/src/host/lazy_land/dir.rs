//! The coherence directory of `VICTORY_LAND_LAZY=3`: per 64 KiB block of
//! title memory, where its newest bytes are.
//!
//! A block that is not in the map is `TitleNewest`: title memory holds its
//! bytes, and every copy that refreshes from it reads them. A block in the
//! map is `CardNewest`: the bytes `[lo, hi)` of it were written by shaders
//! into the card side of the copy `owner`, by the flight that signalled
//! `fence`, and were left there (a held piece of [`super::Table`]). Title
//! memory there is older. Other copies whose card side was brought up to
//! date from the owner's card side, card to card, are its `holders`: their
//! card side is as new as the owner's for the holder's bytes, their CPU side
//! is not.
//!
//! Everything here is pure bookkeeping on numbers (copy ids and title
//! addresses), kept apart so the tests need no card. The table's mutex
//! protects it; nothing here takes a lock or touches memory.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU16, Ordering};

/// Lock-free summary of the blocks that guard a held piece: a count per
/// block number modulo [`Guarded::SLOTS`]. A slot at zero means no held
/// piece has a block that hashes to it, so a look at a range whose slots are
/// all zero needs no lock on the table; a nonzero slot only sends the asker
/// to the table (a false positive costs the lock, never a wrong answer).
/// The table keeps it in step under its own mutex.
pub(crate) struct Guarded {
    slots: [AtomicU16; Guarded::SLOTS],
}

impl Guarded {
    const SLOTS: usize = 1 << 15;

    pub(crate) const fn new() -> Self {
        Self { slots: [const { AtomicU16::new(0) }; Guarded::SLOTS] }
    }

    fn each(at: usize, len: usize, mut f: impl FnMut(usize) -> bool) -> bool {
        if len == 0 {
            return false;
        }
        let (first, last) = (at / crate::watch::BLOCK, at.saturating_add(len - 1) / crate::watch::BLOCK);
        // A range longer than the summary touches every slot.
        if last - first >= Self::SLOTS {
            return f(usize::MAX);
        }
        (first..=last).any(|b| f(b % Self::SLOTS))
    }

    /// A piece guards the blocks of `[at, at + len)`.
    pub(crate) fn add(&self, at: usize, len: usize) {
        Self::each(at, len, |s| {
            if s != usize::MAX {
                self.slots[s].fetch_add(1, Ordering::Release);
            }
            false
        });
    }

    /// That piece is gone.
    pub(crate) fn sub(&self, at: usize, len: usize) {
        Self::each(at, len, |s| {
            if s != usize::MAX {
                let _ = self.slots[s].fetch_update(Ordering::Release, Ordering::Relaxed, |n| Some(n.saturating_sub(1)));
            }
            false
        });
    }

    /// Whether a held piece may guard a block of `[at, at + len)`.
    pub(crate) fn maybe(&self, at: usize, len: usize) -> bool {
        Self::each(at, len, |s| s == usize::MAX || self.slots[s].load(Ordering::Acquire) != 0)
    }
}

/// A copy whose card side is current for title bytes `[lo, hi)` of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Holder {
    pub(crate) id: u64,
    pub(crate) lo: usize,
    pub(crate) hi: usize,
}

/// One block whose newest bytes are in a card side.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CardNewest {
    pub(crate) owner: u64,
    /// Title bytes of this block that are newer in the owner's card side.
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    pub(crate) fence: u64,
    pub(crate) holders: Vec<Holder>,
}

/// Title bytes newer in a card side than in title memory, as one answer
/// of [`Directory::newer_in`]: the owner, the bytes, and whether the asking
/// copy holds them already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Newer {
    pub(crate) owner: u64,
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    pub(crate) held: bool,
}

#[derive(Default)]
pub(crate) struct Directory {
    blocks: BTreeMap<usize, CardNewest>,
    block: usize,
}

impl Directory {
    pub(crate) const fn new(block: usize) -> Self {
        Self { blocks: BTreeMap::new(), block }
    }

    fn size(&self) -> usize {
        if self.block == 0 { crate::watch::BLOCK } else { self.block }
    }

    /// Blocks `[at, at + len)` touches, as a range of block numbers.
    fn blocks_of(&self, at: usize, len: usize) -> std::ops::Range<usize> {
        let b = self.size();
        if len == 0 {
            return at / b..at / b;
        }
        at / b..at.saturating_add(len - 1) / b + 1
    }

    /// Whether any block `[at, at + len)` touches is `CardNewest`.
    pub(crate) fn shares(&self, at: usize, len: usize) -> bool {
        let r = self.blocks_of(at, len);
        !r.is_empty() && self.blocks.range(r).next().is_some()
    }

    /// Title bytes `[at, at + len)` became newest in `owner`'s card side.
    /// False, and nothing changes, if one of their blocks already is
    /// `CardNewest`: one guard can bring down one piece.
    pub(crate) fn card_newest(&mut self, owner: u64, at: usize, len: usize, fence: u64) -> bool {
        if len == 0 || self.shares(at, len) {
            return false;
        }
        let b = self.size();
        let end = at + len;
        for block in self.blocks_of(at, len) {
            let lo = (block * b).max(at);
            let hi = ((block + 1) * b).min(end);
            self.blocks.insert(block, CardNewest { owner, lo, hi, fence, holders: Vec::new() });
        }
        true
    }

    /// Title bytes `[at, at + len)` of `owner` are in title memory again
    /// (fetched and merged, or the memory is gone). Returns the holders of
    /// those blocks, whose CPU sides still have the older bytes.
    pub(crate) fn title_newest(&mut self, owner: u64, at: usize, len: usize) -> Vec<Holder> {
        let mut out = Vec::new();
        for block in self.blocks_of(at, len) {
            if self.blocks.get(&block).is_some_and(|e| e.owner == owner) {
                let entry = self.blocks.remove(&block).expect("looked at");
                out.extend(entry.holders);
            }
        }
        out
    }

    /// Every block whose bytes are newer in a card side and lie in
    /// `[at, at + len)`, byte-exact, as seen by the copy `reader`.
    pub(crate) fn newer_in(&self, reader: u64, at: usize, len: usize) -> Vec<Newer> {
        let end = at.saturating_add(len);
        let mut out: Vec<Newer> = Vec::new();
        for (_, e) in self.blocks.range(self.blocks_of(at, len)) {
            let (lo, hi) = (e.lo.max(at), e.hi.min(end));
            if lo >= hi {
                continue;
            }
            // The reader's own holder range in this block splits it in up
            // to three: before it, in it, after it.
            let mine: Vec<(usize, usize)> = if e.owner == reader {
                vec![(lo, hi)]
            } else {
                let mut m: Vec<(usize, usize)> = e
                    .holders
                    .iter()
                    .filter(|h| h.id == reader)
                    .map(|h| (h.lo.max(lo), h.hi.min(hi)))
                    .filter(|(a, b)| a < b)
                    .collect();
                m.sort_unstable();
                m
            };
            let mut parts: Vec<(usize, usize, bool)> = Vec::new();
            for (a, b) in minus(lo, hi, &mine) {
                parts.push((a, b, false));
            }
            parts.extend(mine.iter().map(|&(a, b)| (a, b, true)));
            parts.sort_unstable();
            for (lo, hi, held) in parts {
                match out.last_mut() {
                    Some(last) if last.owner == e.owner && last.hi == lo && last.held == held => last.hi = hi,
                    _ => out.push(Newer { owner: e.owner, lo, hi, held }),
                }
            }
        }
        out
    }

    /// Whether `[at, at + len)` holds a byte newer in a card side.
    pub(crate) fn any_newer(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len);
        self.blocks.range(self.blocks_of(at, len)).any(|(_, e)| e.lo.max(at) < e.hi.min(end))
    }

    /// Whether `reader` would get an older byte in `[at, at + len)` from
    /// title memory: a newer one is in a card side it neither owns nor holds.
    pub(crate) fn owes(&self, reader: u64, at: usize, len: usize) -> bool {
        self.newer_in(reader, at, len).iter().any(|n| !n.held)
    }

    /// The copy `id`'s card side was made current, card to card, for title
    /// bytes `[at, at + len)` (which lie in `CardNewest` blocks).
    pub(crate) fn hold(&mut self, id: u64, at: usize, len: usize) {
        let end = at.saturating_add(len);
        let r = self.blocks_of(at, len);
        for (_, e) in self.blocks.range_mut(r) {
            let (lo, hi) = (e.lo.max(at), e.hi.min(end));
            if lo >= hi || e.owner == id {
                continue;
            }
            // A holder's ranges in a block join where they meet.
            let (mut lo, mut hi) = (lo, hi);
            while let Some(i) = e.holders.iter().position(|h| h.id == id && h.lo <= hi && lo <= h.hi) {
                let h = e.holders.swap_remove(i);
                lo = lo.min(h.lo);
                hi = hi.max(h.hi);
            }
            e.holders.push(Holder { id, lo, hi });
        }
    }

    /// The copy `id`'s card side no longer has the card bytes it held in
    /// `[at, at + len)` (it is going away, or an alias was given up).
    pub(crate) fn unhold(&mut self, id: u64, at: usize, len: usize) {
        let end = at.saturating_add(len);
        let r = self.blocks_of(at, len);
        for (_, e) in self.blocks.range_mut(r) {
            e.holders.retain(|h| !(h.id == id && h.lo < end && at < h.hi));
        }
    }

    /// Blocks in the map, and holders in them (for the frame line).
    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.blocks.len(), self.blocks.values().map(|e| e.holders.len()).sum())
    }

    #[cfg(test)]
    pub(crate) fn entry(&self, block: usize) -> Option<&CardNewest> {
        self.blocks.get(&block)
    }
}

/// `[from, to)` without the ranges of `cut` (any order, may overlap or lie
/// outside), in order.
pub(crate) fn minus(from: usize, to: usize, cut: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut cut: Vec<(usize, usize)> = cut.iter().copied().filter(|&(a, b)| a < b && a < to && b > from).collect();
    cut.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in cut {
        if a > at {
            out.push((at, a.min(to)));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// What a buffer is used as by a card-to-card copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    Source,
    Dest,
}

/// Barriers a list of copies needs, buffers named by number. Every buffer
/// starts the list in the common state (buffers decay to it at the end of
/// each `ExecuteCommandLists`), so its first use is an implicit promotion;
/// a later use in the other role needs an explicit transition from the
/// state it was promoted to. Returns, per copy, the transitions to record
/// before it: (buffer, from, to).
pub(crate) fn barriers(copies: &[(usize, usize)]) -> Vec<Vec<(usize, Use, Use)>> {
    let mut state: std::collections::HashMap<usize, Use> = std::collections::HashMap::new();
    copies
        .iter()
        .map(|&(src, dst)| {
            let mut before = Vec::new();
            for (buffer, need) in [(src, Use::Source), (dst, Use::Dest)] {
                match state.get(&buffer).copied() {
                    None => {
                        state.insert(buffer, need);
                    }
                    Some(now) if now != need => {
                        before.push((buffer, now, need));
                        state.insert(buffer, need);
                    }
                    Some(_) => {}
                }
            }
            before
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{Directory, Guarded, Holder, Newer, Use, barriers, minus};
    const B: usize = 0x1_0000;

    #[test]
    fn a_piece_makes_its_blocks_card_newest_byte_exact() {
        let mut d = Directory::new(B);
        assert!(d.card_newest(7, B + 0x100, B, 3));
        let first = d.entry(1).unwrap();
        assert_eq!((first.owner, first.lo, first.hi, first.fence), (7, B + 0x100, 2 * B, 3));
        let second = d.entry(2).unwrap();
        assert_eq!((second.lo, second.hi), (2 * B, 2 * B + 0x100));
        // The block's other bytes are title-newest.
        assert!(!d.any_newer(B, 0x100));
        assert!(d.any_newer(B, 0x101));
        assert!(!d.any_newer(2 * B + 0x100, 0x1000));
        // A second piece may not share a block.
        assert!(!d.card_newest(9, 2 * B + 0x8000, 0x10, 4));
        assert!(d.card_newest(9, 3 * B, 0x10, 4));
        assert_eq!(d.counts(), (3, 0));
    }

    #[test]
    fn the_owner_and_the_holders_owe_nothing() {
        let mut d = Directory::new(B);
        d.card_newest(1, B, 2 * B, 5);
        assert!(!d.owes(1, B, 2 * B));
        assert!(d.owes(2, B + 0x10, 0x10));
        d.hold(2, B, B + 0x20);
        assert!(!d.owes(2, B + 0x10, 0x10));
        assert!(!d.owes(2, 2 * B, 0x20));
        assert!(d.owes(2, 2 * B + 0x20, 0x10));
        assert!(d.owes(3, B, 1));
        let n = d.newer_in(2, B, 2 * B);
        assert_eq!(
            n,
            vec![
                Newer { owner: 1, lo: B, hi: 2 * B + 0x20, held: true },
                Newer { owner: 1, lo: 2 * B + 0x20, hi: 3 * B, held: false },
            ]
        );
        // Holding an owner's own bytes records nothing.
        d.hold(1, B, B);
        assert_eq!(d.counts(), (2, 2));
    }

    #[test]
    fn holders_join_and_leave() {
        let mut d = Directory::new(B);
        d.card_newest(1, B, B, 5);
        d.hold(2, B, 0x100);
        d.hold(2, B + 0x100, 0x100);
        assert_eq!(d.entry(1).unwrap().holders, vec![Holder { id: 2, lo: B, hi: B + 0x200 }]);
        // Apart ranges stay apart; the gap is still owed.
        d.hold(2, B + 0x400, 0x100);
        assert_eq!(d.entry(1).unwrap().holders.len(), 2);
        assert!(d.owes(2, B + 0x200, 0x10));
        assert_eq!(
            d.newer_in(2, B, 0x600),
            vec![
                Newer { owner: 1, lo: B, hi: B + 0x200, held: true },
                Newer { owner: 1, lo: B + 0x200, hi: B + 0x400, held: false },
                Newer { owner: 1, lo: B + 0x400, hi: B + 0x500, held: true },
                Newer { owner: 1, lo: B + 0x500, hi: B + 0x600, held: false },
            ]
        );
        d.unhold(2, B + 0x50, 1);
        assert_eq!(d.entry(1).unwrap().holders, vec![Holder { id: 2, lo: B + 0x400, hi: B + 0x500 }]);
        assert!(d.owes(2, B, 1));
    }

    #[test]
    fn fetching_a_piece_gives_back_its_holders_and_only_its_blocks() {
        let mut d = Directory::new(B);
        d.card_newest(1, B, B, 5);
        d.card_newest(4, 4 * B, B, 6);
        d.hold(2, B, B);
        d.hold(3, B + 0x10, 0x10);
        d.hold(2, 4 * B, 0x10);
        // Another owner's bytes stay.
        assert!(d.title_newest(9, B, B).is_empty());
        let back = d.title_newest(1, B, B);
        assert_eq!(back, vec![Holder { id: 2, lo: B, hi: 2 * B }, Holder { id: 3, lo: B + 0x10, hi: B + 0x20 }]);
        assert!(!d.any_newer(B, B));
        assert!(d.any_newer(4 * B, 1));
        assert!(!d.owes(2, 4 * B, 0x10));
        assert_eq!(d.counts(), (1, 1));
    }

    #[test]
    fn newer_in_joins_neighbouring_blocks_of_one_owner() {
        let mut d = Directory::new(B);
        d.card_newest(1, B, 3 * B, 1);
        d.card_newest(2, 4 * B, B, 1);
        let n = d.newer_in(5, 0, 8 * B);
        assert_eq!(
            n,
            vec![
                Newer { owner: 1, lo: B, hi: 4 * B, held: false },
                Newer { owner: 2, lo: 4 * B, hi: 5 * B, held: false },
            ]
        );
        assert!(d.newer_in(5, 0, 0).is_empty());
        assert!(d.newer_in(5, 6 * B, B).is_empty());
    }

    #[test]
    fn the_summary_clears_a_range_no_piece_guards() {
        let g = Guarded::new();
        let b = crate::watch::BLOCK;
        assert!(!g.maybe(0x100 * b, 3 * b));
        g.add(0x100 * b + 5, 2 * b);
        assert!(g.maybe(0x100 * b, 1));
        assert!(g.maybe(0x102 * b + 7, 8));
        assert!(!g.maybe(0x103 * b, b));
        assert!(!g.maybe(0xff * b, b));
        g.add(0x100 * b, 1);
        g.sub(0x100 * b + 5, 2 * b);
        assert!(g.maybe(0x100 * b, 1) && !g.maybe(0x101 * b, b));
        g.sub(0x100 * b, 1);
        g.sub(0x100 * b, 1);
        assert!(!g.maybe(0x100 * b, 8 * b));
        assert!(g.maybe(0, usize::MAX / 2));
    }

    #[test]
    fn a_read_beside_the_held_bytes_of_a_block_is_owed_nothing() {
        // Held bytes [B + 0x1000, B + 0x1800) of block 1; the rest of the
        // block is title-newest, though the guard covers all of it.
        let (lo, hi) = (B + 0x1000, B + 0x1800);
        let mut d = Directory::new(B);
        assert!(d.card_newest(1, lo, hi - lo, 9));
        for (at, len) in [(B, 0x1000), (hi, B - 0x1800), (B, 1), (2 * B - 1, 1), (0, B + 0x1000), (hi, 4 * B)] {
            assert!(d.shares(at, len), "{at:#x}+{len:#x} is in the guarded block");
            assert!(!d.any_newer(at, len), "{at:#x}+{len:#x} has no held byte");
            assert!(d.newer_in(2, at, len).is_empty());
            assert!(!d.owes(2, at, len));
        }
        // One byte of the held ones, at either end, is enough.
        for (at, len) in [(lo - 1, 2), (hi - 1, 1), (lo, 1), (B, 2 * B)] {
            assert!(d.any_newer(at, len), "{at:#x}+{len:#x}");
            assert!(d.owes(2, at, len));
        }
        // And the answer is the overlap, byte-exact.
        assert_eq!(d.newer_in(2, lo - 0x10, 0x20), vec![Newer { owner: 1, lo, hi: lo + 0x10, held: false }]);
        assert_eq!(d.newer_in(2, hi - 0x10, 0x100), vec![Newer { owner: 1, lo: hi - 0x10, hi, held: false }]);
        // Nothing for an empty read, nor a block away.
        assert!(!d.any_newer(lo, 0));
        assert!(!d.shares(2 * B, B));
    }

    #[test]
    fn a_read_over_two_blocks_meets_only_the_held_bytes_it_touches() {
        // Two pieces of one owner, one at the end of block 1 and one at the
        // start of block 3; block 2 is not in the map.
        let mut d = Directory::new(B);
        d.card_newest(1, 2 * B - 0x100, 0x100, 1);
        d.card_newest(1, 3 * B, 0x100, 1);
        assert!(!d.any_newer(B, B - 0x100));
        assert!(!d.any_newer(2 * B, B));
        assert!(!d.any_newer(3 * B + 0x100, B - 0x100));
        assert_eq!(
            d.newer_in(5, B, 3 * B),
            vec![
                Newer { owner: 1, lo: 2 * B - 0x100, hi: 2 * B, held: false },
                Newer { owner: 1, lo: 3 * B, hi: 3 * B + 0x100, held: false },
            ]
        );
        // Taken back by its owner, a piece's bytes are title-newest again.
        assert!(d.title_newest(1, 2 * B - 0x100, 0x100).is_empty());
        assert!(!d.any_newer(B, 2 * B));
        assert!(d.any_newer(3 * B, 1));
    }

    #[test]
    fn minus_cuts_holes_in_order() {
        assert_eq!(minus(0, 100, &[]), vec![(0, 100)]);
        assert_eq!(minus(0, 100, &[(10, 20), (50, 60)]), vec![(0, 10), (20, 50), (60, 100)]);
        assert_eq!(minus(0, 100, &[(50, 60), (10, 20), (15, 55)]), vec![(0, 10), (60, 100)]);
        assert_eq!(minus(10, 20, &[(0, 15), (18, 30)]), vec![(15, 18)]);
        assert!(minus(10, 20, &[(0, 30)]).is_empty());
        assert_eq!(minus(10, 20, &[(30, 40), (0, 5)]), vec![(10, 20)]);
    }

    #[test]
    fn a_buffer_used_both_ways_gets_a_transition() {
        // 0 -> 1, then 1 -> 2: buffer 1 was a destination, now a source.
        let plan = barriers(&[(0, 1), (1, 2), (0, 2), (2, 0)]);
        assert!(plan[0].is_empty());
        assert_eq!(plan[1], vec![(1, Use::Dest, Use::Source)]);
        assert!(plan[2].is_empty());
        assert_eq!(plan[3], vec![(2, Use::Dest, Use::Source), (0, Use::Source, Use::Dest)]);
        assert!(barriers(&[(0, 1), (0, 1), (2, 1)]).iter().all(Vec::is_empty));
    }
}
