//! `VICTORY_SHADER_PIPE=1` (`crate::ir::opt::pipe`): one pass pipeline over the finished
//! module, run until nothing changes. It takes the place of the separate rounds of
//! [`super::opt`] (`VICTORY_SHADER_OPT`'s passes, `VICTORY_SHADER_IR`'s retyping and
//! hoisting) and adds the passes below. Every pass is exact: the module computes the same
//! bits and has the same effects for every input.
//!
//! The module is the typed SSA form of the program (`i1`, `i32`, `float`... values, one
//! definition each); the passes here work on it with use lists ([`Uses`]) built per round.
//!
//! - [`GUARD`] (lanes a value is seen in): the lowering keeps a register's old value in
//!   the lanes a guard masks with `select(guard, new, old)` after every guarded write, and a
//!   guarded sequence reads its own guarded results, so a run of N guarded instructions is
//!   N selects deep. A value whose every reader is arithmetic whose result is itself only
//!   seen where the guard holds (it ends in the kept side of a select on that guard, or on a
//!   guard that implies it) is the same as one made from the guarded values directly:
//!   `select(g, f(select(g, x, o)), o2)` is `select(g, f(x), o2)`. In the same way a
//!   condition known where the value is seen gives its known value there: `and(g, c)` is
//!   `c`, `select(g, a, b)` is `a`. Only values read by instructions without an effect and
//!   with a result for every operand are carried over (no integer division, no derivative,
//!   no read of memory, no operation across lanes): such an instruction computes something
//!   different only in the lanes whose result is dropped.
//! - [`CHAINS`]: shift and mask chains (`(x << k) >> k`, the 24-bit operands of the
//!   console's 24-bit multiplies, masks of values the mask cannot change, masks and shifts
//!   of masks and shifts by constants), and comparisons of a select of two constants
//!   against a constant (an `i1` widened to `0/-1` and tested again is the `i1`).
//! - [`BLOCKS`]: a block whose only way in is an unconditional jump from one block is
//!   appended to that block (the lowering leaves a block per console instruction group and
//!   empty blocks between them): one block's values are then reused and its reads merged by
//!   the block-local passes.
//! - The rounds: [`super::opt`]'s value numbering, folding, branch facts, joins of one
//!   value and branches on constants; [`GUARD`]; [`CHAINS`]; hoisting of what both sides of
//!   a branch compute alike; float joins and selects as floats; dead code. Until a round
//!   changes nothing (at most [`ROUNDS`]).

use super::opt::{ALL, DEAD, FOLD, HOIST, LOADS, REUSE, FACTS, TYPES, map_operands};
use super::{Bin, Cast, Module, Op, Term, TypeDef, V, for_each_operand, successors};

/// Values only seen where a condition holds are made as if it held.
pub const GUARD: u32 = 1 << 12;
/// Shift and mask chains, comparisons of selects of constants.
pub const CHAINS: u32 = 1 << 13;
/// With `VICTORY_GPU_MEM=1`: a read of memory an identical dominating read already made, with
/// no store on the way, is that read (`bitcode/memopt.rs` `reuse_reads`), in every round after
/// the value numbering (which makes the reads' operands one value each) and before dead code.
pub const READS: u32 = 1 << 16;
/// A block that one block alone jumps to, and only it, is that block's continuation.
pub const BLOCKS: u32 = 1 << 15;
/// The pipeline itself (`VICTORY_SHADER_PIPE=1`): every pass of [`super::opt::ALL`],
/// [`TYPES`], [`HOIST`], [`GUARD`] and [`CHAINS`], to a fixed point.
pub const PIPE: u32 = 1 << 14;
/// The passes [`PIPE`] runs.
pub const PIPE_PASSES: u32 = (ALL & (DEAD | FOLD | REUSE | FACTS | LOADS)) | TYPES | HOIST | GUARD | CHAINS | BLOCKS;
/// Rounds of the pipeline at most (a round that changes nothing ends it sooner).
pub const ROUNDS: usize = 16;

/// The most facts kept for one value (the rest are dropped: fewer facts are always sound).
const MAX_FACTS: usize = 32;

/// A use of an instruction's result: by instruction `user` at operand `pos`, or by a
/// block's terminator ([`TERM`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Use {
    user: u32,
    pos: u8,
}
const TERM: u32 = u32::MAX;

/// The readers of every instruction of the blocks reached from the entry.
pub(super) struct Uses {
    of: Vec<Vec<Use>>,
}

impl Uses {
    fn remove(&mut self, v: V, u: Use) {
        if let V::Inst(i) = v {
            let l = &mut self.of[i as usize];
            if let Some(at) = l.iter().position(|x| *x == u) {
                l.swap_remove(at);
            }
        }
    }
    fn add(&mut self, v: V, u: Use) {
        if let V::Inst(i) = v {
            self.of[i as usize].push(u);
        }
    }
}

/// Facts about `i1` values: `(value, holds)`, sorted.
type Facts = Vec<(V, bool)>;

fn insert(f: &mut Facts, x: (V, bool)) {
    if f.len() >= MAX_FACTS {
        return;
    }
    if let Err(at) = f.binary_search(&x) {
        f.insert(at, x);
    }
}

fn intersect(a: &Facts, b: &Facts) -> Facts {
    a.iter().filter(|x| b.binary_search(x).is_ok()).copied().collect()
}

fn knows(f: &Facts, v: V) -> Option<bool> {
    if f.binary_search(&(v, true)).is_ok() {
        Some(true)
    } else if f.binary_search(&(v, false)).is_ok() {
        Some(false)
    } else {
        None
    }
}

impl Module {
    /// [`PIPE`]: the passes in `passes` ([`PIPE_PASSES`] and what the caller adds) in rounds
    /// until one changes nothing.
    pub(super) fn pipeline(&mut self, passes: u32) {
        let merge_passes = passes & (FOLD | REUSE | FACTS | LOADS | super::opt::LEAN);
        for _ in 0..ROUNDS {
            let mut changed = false;
            if merge_passes != 0 {
                changed |= self.merge(merge_passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
            }
            if passes & READS != 0 {
                changed |= self.reuse_reads();
            }
            // The passes below read use lists: what nothing reads any more reads nothing.
            self.drop_dead();
            if passes & GUARD != 0 {
                changed |= self.guard_context();
            }
            if passes & CHAINS != 0 {
                changed |= self.chains();
            }
            if passes & HOIST != 0 {
                changed |= self.hoist();
            }
            if passes & BLOCKS != 0 {
                changed |= self.join_blocks();
            }
            if passes & (TYPES | DEAD | FOLD) == TYPES | DEAD | FOLD {
                changed |= self.retype();
            }
            if !changed {
                break;
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    /// The readers of every instruction placed in a block the entry reaches.
    pub(super) fn uses(&self) -> Uses {
        let reached = self.reached();
        let mut of = vec![Vec::new(); self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let mut pos = 0u8;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        of[j as usize].push(Use { user: i, pos });
                    }
                    pos = pos.saturating_add(1);
                });
            }
            if let Some(Term::CondBr(V::Inst(j), ..)) = blk.term {
                of[j as usize].push(Use { user: TERM, pos: 0 });
            }
        }
        Uses { of }
    }

    /// Whether instruction `w`'s result depends on its operands alone, with a result for
    /// every operand and no reading of other lanes: what it computes in a lane whose result
    /// nothing sees cannot matter (see [`GUARD`]).
    fn lane_local(&self, w: u32) -> bool {
        let inst = &self.insts[w as usize];
        match &inst.op {
            // Integer division by zero has no result; float division has one.
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => self.int_bits(inst.ty).is_none(),
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                // (Instructions no block holds any more may name functions since dropped.)
                let Some(func) = self.funcs.get(*f as usize) else { return false };
                let name = func.name.as_str();
                let math = [
                    "dx.op.unary.",
                    "dx.op.binary.",
                    "dx.op.tertiary.",
                    "dx.op.quaternary.",
                    "dx.op.unaryBits.",
                    "dx.op.dot2.",
                    "dx.op.dot3.",
                    "dx.op.dot4.",
                    "dx.op.legacyF16ToF32",
                    "dx.op.legacyF32ToF16",
                    "dx.op.isSpecialFloat.",
                ];
                if !math.iter().any(|p| name.starts_with(p)) {
                    return false;
                }
                // Derivatives (83-86) read the other lanes of the quad.
                match args.first().and_then(|&a| self.int_k(a)) {
                    Some((_, op)) => !(83..=86).contains(&op),
                    None => false,
                }
            }
            _ => false,
        }
    }

    /// Adds to `f` that `c` is `holds`, and what follows for what `c` is made of.
    fn assume(&self, c: V, holds: bool, f: &mut Facts, depth: u32) {
        if matches!(c, V::Const(_)) {
            return;
        }
        insert(f, (c, holds));
        let V::Inst(i) = c else { return };
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) if holds => {
                self.assume(a, true, f, depth - 1);
                self.assume(b, true, f, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.assume(a, false, f, depth - 1);
                self.assume(b, false, f, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.assume(x, holds != (k != 0), f, depth - 1);
            }
            _ => {}
        }
    }

    /// The facts that hold wherever operand `pos` of `w` matters, given those of `w`'s
    /// result (`ctx`).
    fn operand_facts(&self, w: u32, pos: u8, ctx: &Facts) -> Facts {
        let mut f = ctx.clone();
        if let Op::Select(c, t, e) = self.insts[w as usize].op
            && t != e
        {
            match pos {
                1 => self.assume(c, true, &mut f, 6),
                2 => self.assume(c, false, &mut f, 6),
                _ => {}
            }
        }
        f
    }

    /// `v` as it is wherever the facts `f` hold.
    fn under(&mut self, mut v: V, f: &Facts) -> V {
        for _ in 0..16 {
            let V::Inst(i) = v else { break };
            if let Some(k) = knows(f, v) {
                return self.bool(k);
            }
            let next = match self.insts[i as usize].op {
                Op::Select(c, a, b) => match knows(f, c) {
                    Some(true) => a,
                    Some(false) => b,
                    None => break,
                },
                Op::Bin(op @ (Bin::And | Bin::Or), a, b) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                    let unit = op == Bin::And;
                    match (knows(f, a), knows(f, b)) {
                        (Some(x), _) if x == unit => b,
                        (_, Some(x)) if x == unit => a,
                        (Some(_), _) | (_, Some(_)) => return self.bool(!unit),
                        _ => break,
                    }
                }
                _ => break,
            };
            v = next;
        }
        v
    }

    /// [`GUARD`]: see the module. Returns whether an operand changed.
    pub(super) fn guard_context(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let order = self.dom_order();
        let mut uses = self.uses();
        let n = self.insts.len();
        let mut facts: Vec<Option<Facts>> = vec![None; n];
        let local: Vec<bool> = (0..n as u32).map(|i| self.lane_local(i)).collect();
        let mut changed = false;
        for &b in order.iter().rev() {
            let body = self.blocks[b].body.clone();
            for &w in body.iter().rev() {
                // What holds wherever `w`'s result is seen: what holds at each reader.
                let mut ctx: Option<Facts> = None;
                for u in &uses.of[w as usize] {
                    let at = if u.user == TERM || !local[u.user as usize] {
                        Facts::new()
                    } else {
                        let theirs = facts[u.user as usize].clone().unwrap_or_default();
                        self.operand_facts(u.user, u.pos, &theirs)
                    };
                    ctx = Some(match ctx {
                        None => at,
                        Some(c) => intersect(&c, &at),
                    });
                    if ctx.as_ref().is_some_and(|c| c.is_empty()) {
                        break;
                    }
                }
                let ctx = ctx.unwrap_or_default();
                if local[w as usize] {
                    let mut ops = Vec::new();
                    for_each_operand(&self.insts[w as usize].op, |v| ops.push(v));
                    let mut new_ops = ops.clone();
                    for (pos, &v) in ops.iter().enumerate() {
                        if !matches!(v, V::Inst(_)) {
                            continue;
                        }
                        let f = self.operand_facts(w, pos as u8, &ctx);
                        if f.is_empty() {
                            continue;
                        }
                        let r = self.under(v, &f);
                        if r != v {
                            new_ops[pos] = r;
                        }
                    }
                    if new_ops != ops {
                        changed = true;
                        let mut k = 0;
                        map_operands(&mut self.insts[w as usize].op, |_| {
                            let r = new_ops[k];
                            k += 1;
                            r
                        });
                        for (pos, (&o, &r)) in ops.iter().zip(&new_ops).enumerate() {
                            if o != r {
                                let u = Use { user: w, pos: pos as u8 };
                                uses.remove(o, u);
                                uses.add(r, u);
                            }
                        }
                    }
                }
                facts[w as usize] = Some(ctx);
            }
        }
        changed
    }

    /// [`BLOCKS`]: see the module. Returns whether a block was joined to the one before.
    pub(super) fn join_blocks(&mut self) -> bool {
        let reached = self.reached();
        let n = self.blocks.len();
        let mut preds = vec![0u32; n];
        for b in (0..n).filter(|&b| reached[b]) {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s] += 1;
            }
        }
        let mut changed = false;
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            // Follow the chain: the block taken in may itself end in a jump to one.
            while let Some(Term::Br(s)) = self.blocks[b].term {
                if s == b || s == 0 || preds[s] != 1 || !reached[s] || !self.blocks[s].phis.is_empty() {
                    break;
                }
                let body = std::mem::take(&mut self.blocks[s].body);
                self.blocks[b].body.extend(body);
                self.blocks[b].term = self.blocks[s].term;
                // Not reached any more: written nowhere.
                self.blocks[s].term = Some(Term::Ret);
                preds[s] = 0;
                for &t in successors(self.blocks[b].term).iter() {
                    for k in 0..self.blocks[t].phis.len() {
                        let p = self.blocks[t].phis[k];
                        if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                            for x in incoming.iter_mut() {
                                if x.1 == s {
                                    x.1 = b;
                                }
                            }
                        }
                    }
                }
                changed = true;
            }
        }
        changed
    }

    /// [`CHAINS`]: see the module. Returns whether anything changed.
    pub(super) fn chains(&mut self) -> bool {
        let reached = self.reached();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        let resolve = |repl: &[Option<V>], mut v: V| {
            while let V::Inst(i) = v
                && let Some(r) = repl[i as usize]
            {
                v = r;
            }
            v
        };
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            for n in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[n];
                map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                if let Some(v) = self.chain(i, &mut changed) {
                    repl[i as usize] = Some(v);
                    changed = true;
                }
            }
        }
        if changed {
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for blk in blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }
        changed
    }

    /// One rule of [`CHAINS`] for instruction `i`: the value it is, or new operands for it
    /// (`changed`).
    fn chain(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let bits = self.int_bits(ty)?;
        let op = self.insts[i as usize].op.clone();
        let def = |m: &Module, v: V| match v {
            V::Inst(j) => Some(m.insts[j as usize].op.clone()),
            _ => None,
        };
        match op {
            Op::Bin(op, a, b) if bits == 32 => {
                let kb = self.int_k(b).map(|k| k.1 as u32);
                let ka = self.int_k(a).map(|k| k.1 as u32);
                // The constant on the right of what commutes.
                let (a, kb) = match (op, ka, kb) {
                    (Bin::And | Bin::Or | Bin::Xor, Some(k), None) => (b, Some(k)),
                    _ => (a, kb),
                };
                let k = kb?;
                let inner = def(self, a);
                match (op, inner) {
                    // (x << k) >> k: the low bits of x; x itself when they are all of it.
                    (Bin::LShr, Some(Op::Bin(Bin::Shl, x, s))) if k < 32 && self.int_k(s).map(|s| s.1) == Some(u64::from(k)) => {
                        let low = u32::MAX >> k;
                        if self.max_u32(x) <= u64::from(low) {
                            return Some(x);
                        }
                        let m = self.k(ty, 32, u64::from(low));
                        self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                        *changed = true;
                        None
                    }
                    // Sign-extended from bit 31 - k of a value below it: the value.
                    (Bin::AShr, Some(Op::Bin(Bin::Shl, x, s))) if (1..32).contains(&k) && self.int_k(s).map(|s| s.1) == Some(u64::from(k)) => {
                        (self.max_u32(x) < 1u64 << (31 - k)).then_some(x)
                    }
                    // Shifts of shifts the same way.
                    (Bin::LShr | Bin::Shl, Some(Op::Bin(op2, x, s))) if op2 == op && k < 32 => {
                        let s = self.int_k(s)?.1 as u32;
                        if s >= 32 {
                            return None;
                        }
                        if s + k >= 32 {
                            return Some(self.k(ty, 32, 0));
                        }
                        let t = self.k(ty, 32, u64::from(s + k));
                        self.insts[i as usize].op = Op::Bin(op, x, t);
                        *changed = true;
                        None
                    }
                    // Masks of masks, unions of unions, by constants.
                    (Bin::And | Bin::Or | Bin::Xor, Some(Op::Bin(op2, x, y))) if op2 == op => {
                        let (x, k2) = match (self.int_k(x), self.int_k(y)) {
                            (None, Some((_, k2))) => (x, k2 as u32),
                            (Some((_, k2)), None) => (y, k2 as u32),
                            _ => return self.mask_of_known(i, op, a, k),
                        };
                        let r = match op {
                            Bin::And => k & k2,
                            Bin::Or => k | k2,
                            _ => k ^ k2,
                        };
                        let r = self.k(ty, 32, u64::from(r));
                        self.insts[i as usize].op = Op::Bin(op, x, r);
                        *changed = true;
                        None
                    }
                    // A mask of what a shift leaves: nothing to clear.
                    (Bin::And, Some(Op::Bin(Bin::LShr, _, s))) if self.int_k(s).is_some_and(|s| s.1 < 32) => {
                        let s = self.int_k(s)?.1 as u32;
                        if (u32::MAX >> s) & !k == 0 {
                            return Some(a);
                        }
                        self.mask_of_known(i, op, a, k)
                    }
                    (Bin::And, Some(Op::Bin(Bin::Shl, _, s))) if self.int_k(s).is_some_and(|s| s.1 < 32) => {
                        let s = self.int_k(s)?.1 as u32;
                        if (u32::MAX << s) & !k == 0 {
                            return Some(a);
                        }
                        self.mask_of_known(i, op, a, k)
                    }
                    (Bin::And, _) => self.mask_of_known(i, op, a, k),
                    // Unsigned division and remainder by a power of two.
                    (Bin::UDiv, _) if k.is_power_of_two() => {
                        let s = self.k(ty, 32, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, a, s);
                        *changed = true;
                        None
                    }
                    (Bin::URem, _) if k.is_power_of_two() => {
                        let m = self.k(ty, 32, u64::from(k - 1));
                        self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                        *changed = true;
                        None
                    }
                    _ => None,
                }
            }
            // A comparison of a select of two constants with a constant: the select's
            // condition, or its opposite.
            Op::Cmp(p, a, b) if bits == 1 && (super::pred::EQ..=super::pred::SLE).contains(&p) => {
                let (sel, k, swapped) = match (def(self, a), def(self, b)) {
                    (Some(Op::Select(..)), _) if self.int_k(b).is_some() => (a, b, false),
                    (_, Some(Op::Select(..))) if self.int_k(a).is_some() => (b, a, true),
                    _ => return None,
                };
                let Some(Op::Select(c, t, f)) = def(self, sel) else { return None };
                let (Some((w, kt)), Some((_, kf)), Some((_, kk))) = (self.int_k(t), self.int_k(f), self.int_k(k)) else {
                    return None;
                };
                let holds = |x: u64, y: u64| {
                    let (x, y) = if swapped { (y, x) } else { (x, y) };
                    let s = |v: u64| super::opt::signed_of(w, v);
                    match p {
                        super::pred::EQ => x == y,
                        super::pred::NE => x != y,
                        super::pred::IUGT => x > y,
                        super::pred::IUGE => x >= y,
                        super::pred::IULT => x < y,
                        super::pred::IULE => x <= y,
                        super::pred::SGT => s(x) > s(y),
                        super::pred::SGE => s(x) >= s(y),
                        super::pred::SLT => s(x) < s(y),
                        _ => s(x) <= s(y),
                    }
                };
                match (holds(kt, kk), holds(kf, kk)) {
                    (true, false) => Some(c),
                    (a, b) if a == b => Some(self.bool(a)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `a & k` where the bits `a` can have are all in `k`: `a`.
    fn mask_of_known(&mut self, _i: u32, op: Bin, a: V, k: u32) -> Option<V> {
        if op != Bin::And {
            return None;
        }
        let max = self.max_u32(a);
        let span = if max == 0 { 0 } else { (max + 1).next_power_of_two() - 1 };
        (span & !u64::from(k) == 0).then_some(a)
    }

    /// The blocks reached from the entry, each after every block that dominates it.
    fn dom_order(&self) -> Vec<usize> {
        // Reverse postorder has every dominator before what it dominates.
        let n = self.blocks.len();
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match successors(self.blocks[b].term).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        post
    }

    /// The longest chain of instructions each of which reads the one before (joins start
    /// chains): how many steps of latency one pass through the program waits at most.
    pub(crate) fn chain_depth(&self) -> u32 {
        if self.blocks.is_empty() {
            return 0;
        }
        let mut depth = vec![0u32; self.insts.len()];
        let mut most = 0;
        for b in self.dom_order() {
            for &i in &self.blocks[b].body {
                let mut d = 0;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v
                        && !matches!(self.insts[j as usize].op, Op::Phi(_))
                    {
                        d = d.max(depth[j as usize]);
                    }
                });
                // Annotations and extracts cost no step of their own.
                let own = match &self.insts[i as usize].op {
                    Op::Extract(..) => 0,
                    Op::Cast(Cast::Bitcast, _) => 0,
                    Op::Call(f, _) if self.funcs[*f as usize].name.starts_with("dx.op.annotateHandle") => 0,
                    _ => 1,
                };
                depth[i as usize] = d + own;
                most = most.max(depth[i as usize]);
            }
        }
        most
    }

    /// Whether `ty` is `i1`.
    #[allow(dead_code)]
    fn is_bool(&self, v: V) -> bool {
        self.types[self.type_of(v).0 as usize] == TypeDef::Int(1)
    }
}
