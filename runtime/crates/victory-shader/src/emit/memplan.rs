//! `VICTORY_GPU_MEM=1` ([`super::super::gpu_mem`]): title memory by address
//! (`shader.rs` `SLOT_MEMORY`) reached through a per-program plan instead of
//! one page-directory lookup per access.
//!
//! Without it every `global_*`, `s_load_*` by address and access through a
//! spilled root view reads its page's directory entry, and then, in a branch,
//! notes the page for the host when it has no copy: a read the access's own
//! read waits for, and a branch on that read that everything after it waits
//! for too (the code after a branch on a lane's value does not start before
//! the branch is decided).
//!
//! Here:
//! - **one lookup per address register pair**: the accesses at the address
//!   plus a constant offset (the immediate offsets of `global_load_dword v,
//!   v[a:a+1], off offset:k`, the four 16-byte pieces of an `s_load_dwordx16`)
//!   share the lookup of the address itself, wherever it was made in a block
//!   that dominates them. The lookup reads the entries of the address' page
//!   and of the page after it in one read (four dwords), so an offset that
//!   crosses into the next page takes that page's own copy, start and
//!   read-only bit: the same copy and byte as a lookup of its own. An offset
//!   below the address or of 64 KiB or more gets a lookup of its own.
//! - **no branch where the lookup is**: whether the page an access reaches
//!   has no copy is kept, and the notes for the host are made at the end of
//!   the block the access is in, one branch for all of that block's notes
//!   ([`Plan::notes`], [`Lower::write_notes`]). Each access notes exactly the
//!   page it reaches, under its own lane guard, as a lookup of its own did.
//!
//! The directory has one more entry than [`super::super::MEMORY_PAGES`] for
//! the read of the last page's pair (`victory-gpu` `memory.rs` makes it with
//! the switch; it is never filled).

use std::collections::HashMap;

use super::{Lower, V};
use crate::emit::bitcode::{Attr, Bin, Tag, Term, pred};
use crate::native::RootType;

/// One lookup: the entries of the page of an address and of the page after.
#[derive(Clone, Copy)]
pub(super) struct Lookup {
    /// The block it is made in.
    block: usize,
    /// The page (clamped into the directory) and the address' byte in it.
    page: V,
    within: V,
    /// Per page (this one, the next): the entry's first dword as it is (the
    /// read-only bit is its sign) and its second (the page's byte in the copy).
    number: [V; 2],
    start: [V; 2],
}

/// What [`Lower`] keeps for the plan.
#[derive(Default)]
pub(super) struct Plan {
    /// Lookups by the address' two dwords.
    lookups: HashMap<(V, V), Vec<Lookup>>,
    /// Per block: the notes to make at its end (whether to note, the page).
    notes: Vec<(usize, V, V)>,
    /// Whether one block dominates another (as the blocks are joined when asked).
    dominates: HashMap<(usize, usize), bool>,
}

impl Lower<'_> {
    /// Whether block `a` dominates block `b` as far as the branches made so far say. The
    /// lowering makes structured code: a branch made later starts in a block made later or
    /// goes back to a loop's head, and neither makes a way to `b` round `a`.
    fn plan_dominates(&mut self, a: usize, b: usize) -> bool {
        if a == b {
            return true;
        }
        if let Some(&d) = self.plan.dominates.get(&(a, b)) {
            return d;
        }
        let preds = self.s.m.predecessors();
        let entry = 0;
        let mut seen = vec![false; preds.len()];
        seen[a] = true;
        let mut work = vec![b];
        seen[b] = true;
        let mut reached_entry = false;
        while let Some(x) = work.pop() {
            if x == entry || preds[x].is_empty() {
                reached_entry = true;
                break;
            }
            for &p in &preds[x] {
                if !seen[p] {
                    seen[p] = true;
                    work.push(p);
                }
            }
        }
        let d = !reached_entry;
        self.plan.dominates.insert((a, b), d);
        d
    }

    /// The lookup of the 40-bit address `lo`, `hi` (made here unless one in a block that
    /// dominates this one has it).
    fn plan_lookup(&mut self, lo: V, hi: V) -> Lookup {
        let cur = self.cur;
        let known = self.plan.lookups.get(&(lo, hi)).cloned().unwrap_or_default();
        for l in known {
            if self.plan_dominates(l.block, cur) {
                return l;
            }
        }
        use super::super::shader::{MEMORY_PAGES, SLOT_MEMORY};
        let c = self.cur;
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let (k16, k8) = (self.s.m.i32(16), self.s.m.i32(0xFF));
        let low = self.s.m.bin(c, Bin::LShr, lo, k16);
        let high = self.s.m.bin(c, Bin::And, hi, k8);
        let high = self.s.m.bin(c, Bin::Shl, high, k16);
        let page = self.s.m.bin(c, Bin::Or, low, high);
        let last = self.s.m.i32(MEMORY_PAGES - 1);
        let page = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        self.s.m.tag(page, Tag::Clamp);
        let k3 = self.s.m.i32(3);
        let at = self.s.m.bin(c, Bin::Shl, page, k3);
        let directory = self.s.root_srv_handle(SLOT_MEMORY);
        let (iu, all, align) = (self.s.m.undef(i32t), self.s.m.i8(0xF), self.s.m.i32(8));
        let entry = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[directory, at, iu, all, align]);
        self.s.m.tag(entry, Tag::Directory);
        let mut words = [V::Inst(0); 4];
        for (k, w) in words.iter_mut().enumerate() {
            let x = self.s.m.extract(c, entry, k as u32);
            *w = self.as_int(x);
        }
        let k64k = self.s.m.i32(0xFFFF);
        let within = self.s.m.bin(c, Bin::And, lo, k64k);
        let l = Lookup { block: c, page, within, number: [words[0], words[2]], start: [words[1], words[3]] };
        self.plan.lookups.entry((lo, hi)).or_default().push(l);
        l
    }

    /// Title memory at the address `lo`, `hi` plus `offset` (signed, the instruction's): the
    /// raw view of the host copy and the byte in it, as [`Lower::memory`] gives, in the block
    /// the lowering is in (no branch). The page's note for the host is left for the end of the
    /// block ([`Lower::write_notes`]). Sets `page_there`.
    pub(super) fn plan_memory(&mut self, lo: V, hi: V, offset: i64, guard: Option<V>, store: bool) -> (V, V) {
        use super::super::shader::{MEMORY_READ_ONLY, USER_MEMORY_BASE};
        let (lo, hi, k) = if (0..0x1_0000).contains(&offset) {
            (lo, hi, offset as u32)
        } else {
            let (lo, hi) = self.address_plus(lo, hi, offset as i32);
            (lo, hi, 0)
        };
        let l = self.plan_lookup(lo, hi);
        let c = self.cur;
        let (number, start, page, within) = if k == 0 {
            (l.number[0], l.start[0], l.page, l.within)
        } else {
            let kv = self.s.m.i32(k);
            let sum = self.s.m.bin(c, Bin::Add, l.within, kv);
            let top = self.s.m.i32(0x1_0000);
            let next = self.s.m.cmp(c, pred::IUGE, sum, top);
            let number = self.s.m.select(c, next, l.number[1], l.number[0]);
            let start = self.s.m.select(c, next, l.start[1], l.start[0]);
            let one = self.s.m.i32(1);
            let up = self.s.m.bin(c, Bin::Add, l.page, one);
            let page = self.s.m.select(c, next, up, l.page);
            let k64k = self.s.m.i32(0xFFFF);
            let within = self.s.m.bin(c, Bin::And, sum, k64k);
            (number, start, page, within)
        };
        let mask = self.s.m.i32(!MEMORY_READ_ONLY);
        let copy = self.s.m.bin(c, Bin::And, number, mask);
        let zero = self.s.m.i32(0);
        let mut missing = self.s.m.cmp(c, pred::EQ, copy, zero);
        if let Some(g) = guard {
            missing = self.s.m.bin(c, Bin::And, missing, g);
        }
        self.plan.notes.push((c, missing, page));
        self.page_there = Some(self.s.m.cmp(c, pred::NE, copy, zero));
        let copy = if store {
            let closed = self.s.m.cmp(c, pred::SLT, number, zero);
            self.s.m.select(c, closed, zero, copy)
        } else {
            copy
        };
        let base = self.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
        let slot = self.s.m.bin(c, Bin::Add, base, copy);
        let coherent = if crate::spill::is_spilled(self.x.native) { 0x4000 } else { 0 };
        let h = self.s.heap_handle(c, slot, false, true, (11 | 0x1000 | coherent, 0));
        let byte = self.s.m.bin(c, Bin::Add, start, within);
        (h, byte)
    }

    /// The notes [`Lower::plan_memory`] left: at the end of each block that has some, one
    /// branch on whether any is to be made, and in it each one's page at its place in the
    /// host's buffer (a note not to be made goes to the buffer's first dword, which nothing
    /// reads). The page is clamped as [`Lower::memory`] clamps it.
    pub(super) fn write_notes(&mut self) {
        use super::super::shader::{MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS};
        let notes = std::mem::take(&mut self.plan.notes);
        let mut by_block: Vec<(usize, Vec<(V, V)>)> = Vec::new();
        for (b, cond, page) in notes {
            match by_block.iter_mut().find(|x| x.0 == b) {
                Some(x) => {
                    if !x.1.contains(&(cond, page)) {
                        x.1.push((cond, page));
                    }
                }
                None => by_block.push((b, vec![(cond, page)])),
            }
        }
        for (b, list) in by_block {
            if self.s.m.successors_of(b).is_empty() && !self.s.m.returns(b) {
                // A block never finished is never run.
                continue;
            }
            let mut any = list[0].0;
            for &(cond, _) in &list[1..] {
                any = self.s.m.bin(b, Bin::Or, any, cond);
            }
            let rest = self.s.m.split_tail(b);
            let noting = self.s.m.new_block();
            self.s.m.terminate(b, Term::CondBr(any, noting, rest));
            let n = noting;
            let i32t = self.s.t.i32;
            let iu = self.s.m.undef(i32t);
            let faults = self.s.root_uav_handle(SLOT_FAULTS);
            let (places, one, k2) = (self.s.m.i32(MEMORY_FAULTS - 1), self.s.m.i32(1), self.s.m.i32(2));
            let (last, zero) = (self.s.m.i32(MEMORY_PAGES - 1), self.s.m.i32(0));
            let (mask, align) = (self.s.m.i8(1), self.s.m.i32(4));
            let void = self.s.t.void;
            for (cond, page) in list {
                let page = self.s.op(n, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
                let place = self.s.m.bin(n, Bin::URem, page, places);
                let place = self.s.m.bin(n, Bin::Add, place, one);
                let place = self.s.m.bin(n, Bin::Shl, place, k2);
                let place = self.s.m.select(n, cond, place, zero);
                self.s.op(n, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[faults, place, iu, page, iu, iu, iu, mask, align]);
            }
            self.s.m.terminate(n, Term::Br(rest));
        }
    }
}
