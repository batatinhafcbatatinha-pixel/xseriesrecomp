//! Rewrites of the semantic IR, each with the proof it needs from [`crate::analysis`].
//!
//! | rule | replaces | proof obligation |
//! |---|---|---|
//! | `legacy` | [`Op::LegacyMul`] by [`Op::FMul`] | for every pair of values the factors may take with one of them a zero, the plain product is the positive zero too: the other factor is a number, not an infinity, and the signs agree. (Or both factors are one value.) |
//! | `minmax` | [`Op::FMin`]/[`Op::FMax`] by the target's own | the operands are never zeros of unlike sign |
//! | `shift` | console shifts by the target's | the count's range ends below 32 |
//! | `mul24` | [`Op::Mul24`] by [`Op::Mul`] | both operands' ranges end below 2^24 (unsigned), 2^23 (signed) |
//! | `bfe` | [`Op::Bfe`] by a shift and a mask | first bit and count are constants |
//! | `guard` | `select(guard, new, old)` of a guarded vector write by `new` | no lane outside the guard observes the result ([`crate::mask`]: observed(select) ∧ ¬guard is unsatisfiable); or `old` is a register the program never wrote ([`Op::Undef`]) |
//!
//! Then the usual clean-up, whole-function because the form is SSA from the start:
//! constant folding, identities, value numbering under dominance, dead code.

use std::collections::HashMap;

use victory_shader::ShaderError;

use crate::analysis::{Facts, analyse, analyse_local};
use crate::sir::{BOOL, F32, Func, I32, IPred, Op, Term, Ty, Val};

/// How often each rule fired, and how often its operation was left as it is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub legacy: (u32, u32),
    pub minmax: (u32, u32),
    pub shift: (u32, u32),
    pub mul24: (u32, u32),
    pub bfe: (u32, u32),
    pub guard: (u32, u32),
    pub folded: u32,
    pub numbered: u32,
    pub dead: u32,
    /// Of the proofs for `legacy` and `minmax`: those that do not hold without the facts
    /// about joined values (chosen by control flow, or carried around a loop): out of reach
    /// when each instruction is lowered on its own.
    pub via_join: u32,
    /// Rule, machine offset, through a join.
    pub proofs: Vec<(&'static str, u32, bool)>,
    /// Guarded writes proven to need no old value ([`crate::mask`]): machine offset, VGPR.
    pub quiet: Vec<(u32, u8)>,
}

impl Stats {
    pub fn add(&mut self, o: &Stats) {
        for (a, b) in [
            (&mut self.legacy, o.legacy),
            (&mut self.minmax, o.minmax),
            (&mut self.shift, o.shift),
            (&mut self.mul24, o.mul24),
            (&mut self.bfe, o.bfe),
            (&mut self.guard, o.guard),
        ] {
            a.0 += b.0;
            a.1 += b.1;
        }
        self.folded += o.folded;
        self.numbered += o.numbered;
        self.dead += o.dead;
        self.via_join += o.via_join;
    }
}

/// Removes what nothing with an effect needs; fails if something this translator could not
/// express is still needed.
pub fn dead_code(f: &mut Func) -> Result<u32, ShaderError> {
    let mut live = vec![false; f.insts.len()];
    let mut work: Vec<Val> = Vec::new();
    for b in &f.blocks {
        if let Term::Branch { cond, .. } = b.term {
            work.push(cond);
        }
        work.extend(b.insts.iter().copied().filter(|&v| f.inst(v).op.has_effect()));
    }
    while let Some(v) = work.pop() {
        if std::mem::replace(&mut live[v.0 as usize], true) {
            continue;
        }
        work.extend(f.inst(v).args.iter().copied());
    }
    for (n, i) in f.insts.iter().enumerate() {
        if let (true, Op::Poison(what)) = (live[n], &i.op) {
            return Err(ShaderError::Unsupported { offset: 0, what });
        }
    }
    let mut removed = 0;
    for b in &mut f.blocks {
        let before = b.insts.len();
        b.insts.retain(|v| live[v.0 as usize]);
        removed += (before - b.insts.len()) as u32;
    }
    Ok(removed)
}

fn replace_all(f: &mut Func, map: &HashMap<Val, Val>) {
    if map.is_empty() {
        return;
    }
    let find = |mut v: Val| {
        while let Some(&n) = map.get(&v) {
            v = n;
        }
        v
    };
    for i in &mut f.insts {
        for a in &mut i.args {
            *a = find(*a);
        }
    }
    for b in &mut f.blocks {
        if let Term::Branch { cond, .. } = &mut b.term {
            *cond = find(*cond);
        }
        b.insts.retain(|v| !map.contains_key(v));
    }
}

fn leaf(f: &mut Func, ty: Ty, k: u64) -> Val {
    f.raw(crate::sir::Inst { op: Op::Const(k), ty, args: Vec::new(), block: usize::MAX })
}

/// The proven rewrites, one sweep. Returns whether anything changed.
fn prove(f: &mut Func, facts: &Facts, local: &Facts, s: &mut Stats, count_kept: bool) -> bool {
    let mut map: HashMap<Val, Val> = HashMap::new();
    let mut changed = false;
    let order: Vec<Val> = f.blocks.iter().flat_map(|b| b.insts.iter().copied()).collect();
    for v in order {
        let i = f.inst(v).clone();
        let kept = |slot: &mut (u32, u32)| {
            if count_kept {
                slot.1 += 1;
            }
        };
        match i.op {
            Op::LegacyMul => {
                // With `z` a zero: is `z × o` the positive zero for every value of `o`?
                let fine = |z: &crate::analysis::FRange, o: &crate::analysis::FRange| {
                    !z.may_zero()
                        || (!o.nan
                            && !o.may_inf()
                            && !(z.pos_zero && o.may_negative())
                            && !(z.neg_zero && o.may_positive()))
                };
                let holds = |facts: &Facts| {
                    let (a, b) = (facts.float(i.args[0]), facts.float(i.args[1]));
                    i.args[0] == i.args[1] || (fine(&a, &b) && fine(&b, &a))
                };
                if holds(facts) {
                    f.insts[v.0 as usize].op = Op::FMul;
                    s.legacy.0 += 1;
                    let join = !holds(local);
                    s.via_join += u32::from(join);
                    s.proofs.push(("legacy", f.origin[v.0 as usize], join));
                } else {
                    kept(&mut s.legacy);
                }
                changed |= holds(facts);
            }
            Op::FMin | Op::FMax => {
                let holds = |facts: &Facts| {
                    let (a, b) = (facts.float(i.args[0]), facts.float(i.args[1]));
                    !((a.pos_zero && b.neg_zero) || (a.neg_zero && b.pos_zero)) || i.args[0] == i.args[1]
                };
                if holds(facts) {
                    f.insts[v.0 as usize].op = if i.op == Op::FMin { Op::FMinPlain } else { Op::FMaxPlain };
                    s.minmax.0 += 1;
                    let join = !holds(local);
                    s.via_join += u32::from(join);
                    s.proofs.push(("minmax", f.origin[v.0 as usize], join));
                    changed = true;
                } else {
                    kept(&mut s.minmax);
                }
            }
            Op::Shl | Op::LShr | Op::AShr => {
                if facts.int(i.args[1]).hi < 32 {
                    f.insts[v.0 as usize].op = match i.op {
                        Op::Shl => Op::ShlPlain,
                        Op::LShr => Op::LShrPlain,
                        _ => Op::AShrPlain,
                    };
                    s.shift.0 += 1;
                    changed = true;
                } else {
                    kept(&mut s.shift);
                }
            }
            Op::Mul24 { signed } => {
                let bound = if signed { 0x7F_FFFF } else { 0xFF_FFFF };
                if facts.int(i.args[0]).hi <= bound && facts.int(i.args[1]).hi <= bound {
                    f.insts[v.0 as usize].op = Op::Mul;
                    s.mul24.0 += 1;
                    changed = true;
                } else {
                    kept(&mut s.mul24);
                }
            }
            Op::Bfe { signed: false } => {
                let (off, w) = (facts.int(i.args[1]), facts.int(i.args[2]));
                if off.lo == off.hi && w.lo == w.hi && off.lo < 32 {
                    let mask = if w.lo >= 32 { u32::MAX } else { (1u32 << w.lo) - 1 };
                    let k = leaf(f, I32, u64::from(mask));
                    let block = i.block;
                    let at = f.blocks[block].insts.iter().position(|&x| x == v).expect("in its block");
                    f.at = f.origin[v.0 as usize];
                    let sh = f.raw(crate::sir::Inst { op: Op::LShrPlain, ty: I32, args: vec![i.args[0], i.args[1]], block });
                    f.blocks[block].insts.insert(at, sh);
                    let me = &mut f.insts[v.0 as usize];
                    (me.op, me.args) = (Op::And, vec![sh, k]);
                    s.bfe.0 += 1;
                    changed = true;
                } else {
                    kept(&mut s.bfe);
                }
            }
            Op::Select => {
                let (c, t, e) = (i.args[0], i.args[1], i.args[2]);
                if f.inst(e).op == Op::Undef {
                    map.insert(v, t);
                    s.guard.0 += 1;
                    changed = true;
                } else if t == e {
                    map.insert(v, t);
                    changed = true;
                } else if let Some(k) = f.const_of(c) {
                    map.insert(v, if k != 0 { t } else { e });
                    changed = true;
                } else if count_kept {
                    s.guard.1 += 1;
                }
            }
            _ => {}
        }
    }
    replace_all(f, &map);
    changed
}

/// Constants and identities.
fn fold(f: &mut Func, s: &mut Stats) -> bool {
    let mut map: HashMap<Val, Val> = HashMap::new();
    let order: Vec<Val> = f.blocks.iter().flat_map(|b| b.insts.iter().copied()).collect();
    for v in order {
        let i = f.inst(v).clone();
        let k = |n: usize| i.args.get(n).and_then(|&a| f.const_of(a));
        let int = i.ty == I32;
        let to = match (&i.op, k(0), k(1)) {
            (Op::Add, Some(a), Some(b)) if int => Some(Err((a as u32).wrapping_add(b as u32))),
            (Op::Sub, Some(a), Some(b)) if int => Some(Err((a as u32).wrapping_sub(b as u32))),
            (Op::Mul, Some(a), Some(b)) if int => Some(Err((a as u32).wrapping_mul(b as u32))),
            (Op::And, Some(a), Some(b)) if int => Some(Err((a & b) as u32)),
            (Op::Or, Some(a), Some(b)) if int => Some(Err((a | b) as u32)),
            (Op::Xor, Some(a), Some(b)) if int => Some(Err((a ^ b) as u32)),
            (Op::ShlPlain, Some(a), Some(b)) if b < 32 => Some(Err((a as u32) << b)),
            (Op::LShrPlain, Some(a), Some(b)) if b < 32 => Some(Err((a as u32) >> b)),
            (Op::Add | Op::Or | Op::Xor | Op::Sub | Op::ShlPlain | Op::LShrPlain | Op::AShrPlain, _, Some(0)) if int => {
                Some(Ok(i.args[0]))
            }
            (Op::Add | Op::Or | Op::Xor, Some(0), _) if int => Some(Ok(i.args[1])),
            (Op::And, _, Some(0xFFFF_FFFF)) if int => Some(Ok(i.args[0])),
            (Op::And, Some(0xFFFF_FFFF), _) if int => Some(Ok(i.args[1])),
            (Op::And, _, Some(1)) | (Op::Or, _, Some(0)) if i.ty == BOOL => Some(Ok(i.args[0])),
            (Op::And, Some(1), _) | (Op::Or, Some(0), _) if i.ty == BOOL => Some(Ok(i.args[1])),
            (Op::Not, _, _) if f.inst(i.args[0]).op == Op::Not && f.inst(i.args[0]).ty == i.ty => {
                Some(Ok(f.inst(i.args[0]).args[0]))
            }
            (Op::Float, _, _) if f.inst(i.args[0]).op == Op::Bits => Some(Ok(f.inst(i.args[0]).args[0])),
            (Op::Bits, _, _) if f.inst(i.args[0]).op == Op::Float => Some(Ok(f.inst(i.args[0]).args[0])),
            (Op::Float, Some(a), _) => Some(Err(a as u32)),
            (Op::Bits, Some(a), _) => Some(Err(a as u32)),
            (Op::ICmp(IPred::Ne), _, Some(0)) if f.inst(i.args[0]).op == Op::ZExt => Some(Ok(f.inst(i.args[0]).args[0])),
            _ => None,
        };
        match to {
            Some(Ok(x)) if f.ty(x) == i.ty => {
                map.insert(v, x);
            }
            Some(Err(c)) => {
                let x = leaf(f, i.ty, u64::from(c));
                map.insert(v, x);
            }
            _ => {}
        }
    }
    s.folded += map.len() as u32;
    let changed = !map.is_empty();
    replace_all(f, &map);
    changed
}

/// Value numbering: a pure operation equal to one in a dominating block (or earlier in its
/// own) is that one.
fn number(f: &mut Func, s: &mut Stats) -> bool {
    let idom = f.idoms();
    let mut map: HashMap<Val, Val> = HashMap::new();
    // Constants first: one leaf per (type, value).
    let mut leaves: HashMap<(Ty, u64), Val> = HashMap::new();
    for n in 0..f.insts.len() {
        if let Op::Const(k) = f.insts[n].op {
            let v = Val(n as u32);
            let first = *leaves.entry((f.insts[n].ty, k)).or_insert(v);
            if first != v {
                map.insert(v, first);
            }
        }
    }
    let consts = map.len();
    replace_all(f, &map);
    map.clear();
    let mut seen: HashMap<(Op, Ty, Vec<Val>), Vec<Val>> = HashMap::new();
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if b == 0 {
            return false;
        }
        b = idom[b];
    };
    let find = |map: &HashMap<Val, Val>, mut v: Val| {
        while let Some(&n) = map.get(&v) {
            v = n;
        }
        v
    };
    for bn in 0..f.blocks.len() {
        for at in 0..f.blocks[bn].insts.len() {
            let v = f.blocks[bn].insts[at];
            let i = f.inst(v);
            if !i.op.is_pure() || i.ty == Ty::Handle {
                continue;
            }
            let mut args: Vec<Val> = i.args.iter().map(|&a| find(&map, a)).collect();
            if matches!(i.op, Op::Add | Op::Mul | Op::And | Op::Or | Op::Xor | Op::FAdd | Op::FMul) {
                args.sort();
            }
            let key = (i.op.clone(), i.ty, args);
            let same = seen.entry(key).or_default();
            match same.iter().find(|&&o| dominates(f.inst(o).block, bn)) {
                Some(&o) => {
                    map.insert(v, o);
                }
                None => same.push(v),
            }
        }
    }
    s.numbered += map.len() as u32;
    let changed = !map.is_empty() || consts != 0;
    replace_all(f, &map);
    changed
}

/// Runs the rules to a fixed point. The function is refused if something this translator
/// cannot express is needed.
pub fn optimise(f: &mut Func) -> Result<Stats, ShaderError> {
    let mut s = Stats::default();
    s.dead += dead_code(f)?;
    for round in 0..8 {
        // Guarded writes whose old value no lane observes (before values are merged, so
        // each still stands for its own machine instruction).
        if round < 2 {
            let dead = crate::mask::dead_guards(f);
            let map: HashMap<Val, Val> = dead.iter().map(|&v| (v, f.inst(v).args[1])).collect();
            for &(v, offset, reg) in &f.guard_writes {
                if map.contains_key(&v) {
                    s.quiet.push((offset, reg));
                }
            }
            s.guard.0 += map.len() as u32;
            // (a float written where the register was typed as an integer keeps its type)
            let map: HashMap<Val, Val> = map.into_iter().filter(|(v, n)| f.ty(*v) == f.ty(*n)).collect();
            replace_all(f, &map);
            s.dead += dead_code(f)?;
        }
        let (facts, local) = (analyse(f), analyse_local(f));
        let mut changed = prove(f, &facts, &local, &mut s, false);
        changed |= fold(f, &mut s);
        changed |= number(f, &mut s);
        s.dead += dead_code(f)?;
        if !changed {
            break;
        }
    }
    // What the proofs did not reach, counted once.
    let facts = analyse(f);
    let mut left = Stats::default();
    prove(&mut f.clone(), &facts, &facts, &mut left, true);
    s.legacy.1 = left.legacy.1 + left.legacy.0;
    s.minmax.1 = left.minmax.1 + left.minmax.0;
    s.shift.1 = left.shift.1 + left.shift.0;
    s.mul24.1 = left.mul24.1 + left.mul24.0;
    s.bfe.1 = left.bfe.1 + left.bfe.0;
    s.guard.1 = f.guard_writes.iter().filter(|g| f.inst(g.0).op == Op::Select && f.inst(g.0).block != usize::MAX && f.blocks[f.inst(g.0).block].insts.contains(&g.0)).count() as u32;
    let _ = F32;
    Ok(s)
}
