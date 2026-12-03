//! Masked liveness: which guarded writes need no old value.
//!
//! A vector write under a lane guard `g` is `select(g, new, old)`: the lanes outside `g`
//! keep what the register held. The select is only needed if some lane outside `g` ever
//! OBSERVES the result. This analysis computes, for every value, the lanes in which it may
//! be observed, as a boolean function of the lane (a decision diagram over the function's
//! boolean values):
//!
//! * an effect (a store, a branch) observes its operands in the lanes that reach it, a
//!   guarded store only in the lanes of its guard;
//! * a pure operation observes its operands where its own result is observed;
//! * `select(c, t, e)` observes `t` where `c` holds and `e` where it does not;
//! * a join observes each incoming value where the join is observed; around a loop's back
//!   edge the condition is given up (every lane), because a boolean made in the loop is
//!   another value in the next turn;
//! * an instruction this translator has no rule for ([`Op::Unknown`]) that may read other
//!   lanes or works on the wave as a whole observes its operands in EVERY lane, reached or
//!   not; one of the lane's own (a texture or buffer access) where it runs.
//!
//! **Proof obligation of the rule**: `observed(select) ∧ ¬g` is unsatisfiable. Then no lane
//! outside the guard reads the value, and `new` alone will do.
//!
//! The old translator has this for one case (`Structured::quiet`, `VICTORY_SHADER_LEAN=2`:
//! every use in the same block, after the write, under an implying guard); here uses may
//! be anywhere in the function, behind joins and inside other guarded writes.

use std::collections::HashMap;

use crate::sir::{BOOL, Func, Op, Term, Val};

const F: u32 = 0;
const T: u32 = 1;
/// Past this many nodes the analysis gives up (proves nothing).
const MAX_NODES: usize = 1 << 22;

/// `XLAT_BDD_NODES` overrides [`MAX_NODES`] (a measurement aid).
fn max_nodes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XLAT_BDD_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_NODES))
}

/// Functions the analysis gave up on since the start (diagnostics).
pub static GAVE_UP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

struct Bdd {
    /// (variable, low, high); 0 and 1 are the constants.
    nodes: Vec<(u32, u32, u32)>,
    unique: HashMap<(u32, u32, u32), u32>,
    memo: HashMap<(u32, u32, u32), u32>,
    vars: HashMap<Val, u32>,
    of: HashMap<Val, u32>,
    overflow: bool,
}

impl Bdd {
    fn new() -> Self {
        Bdd {
            nodes: vec![(u32::MAX, 0, 0), (u32::MAX, 1, 1)],
            unique: HashMap::new(),
            memo: HashMap::new(),
            vars: HashMap::new(),
            of: HashMap::new(),
            overflow: false,
        }
    }

    fn node(&mut self, var: u32, lo: u32, hi: u32) -> u32 {
        if lo == hi {
            return lo;
        }
        if let Some(&n) = self.unique.get(&(var, lo, hi)) {
            return n;
        }
        if self.nodes.len() >= max_nodes() {
            self.overflow = true;
            return T;
        }
        let n = self.nodes.len() as u32;
        self.nodes.push((var, lo, hi));
        self.unique.insert((var, lo, hi), n);
        n
    }

    fn var_of(&self, n: u32) -> u32 {
        self.nodes[n as usize].0
    }

    fn ite(&mut self, c: u32, t: u32, e: u32) -> u32 {
        if c == T {
            return t;
        }
        if c == F {
            return e;
        }
        if t == e {
            return t;
        }
        if t == T && e == F {
            return c;
        }
        if let Some(&r) = self.memo.get(&(c, t, e)) {
            return r;
        }
        let top = [c, t, e].into_iter().map(|n| self.var_of(n)).min().expect("three");
        let split = |b: &Self, n: u32| {
            let (v, lo, hi) = b.nodes[n as usize];
            if v == top { (lo, hi) } else { (n, n) }
        };
        let ((c0, c1), (t0, t1), (e0, e1)) = (split(self, c), split(self, t), split(self, e));
        let lo = self.ite(c0, t0, e0);
        let hi = self.ite(c1, t1, e1);
        let r = self.node(top, lo, hi);
        self.memo.insert((c, t, e), r);
        r
    }

    fn and(&mut self, a: u32, b: u32) -> u32 {
        self.ite(a, b, F)
    }

    fn or(&mut self, a: u32, b: u32) -> u32 {
        self.ite(a, T, b)
    }

    fn not(&mut self, a: u32) -> u32 {
        self.ite(a, F, T)
    }

    /// The lane's boolean `v` as a function of the boolean values it is made of.
    fn value(&mut self, f: &Func, v: Val) -> u32 {
        if let Some(&n) = self.of.get(&v) {
            return n;
        }
        let i = f.inst(v);
        let n = match (&i.op, i.ty == BOOL) {
            (Op::Const(k), _) => u32::from(*k != 0),
            (Op::Not, true) => {
                let a = self.value(f, i.args[0]);
                self.not(a)
            }
            (Op::And, true) => {
                let (a, b) = (self.value(f, i.args[0]), self.value(f, i.args[1]));
                self.and(a, b)
            }
            (Op::Or, true) => {
                let (a, b) = (self.value(f, i.args[0]), self.value(f, i.args[1]));
                self.or(a, b)
            }
            (Op::Select, true) => {
                let (c, t, e) = (self.value(f, i.args[0]), self.value(f, i.args[1]), self.value(f, i.args[2]));
                self.ite(c, t, e)
            }
            _ => {
                let next = self.vars.len() as u32;
                let var = *self.vars.entry(v).or_insert(next);
                self.node(var, F, T)
            }
        };
        self.of.insert(v, n);
        n
    }
}

/// The guarded writes of `f` ([`Func::guard_writes`]) whose old value no lane observes:
/// each `select(guard, new, old)` may be replaced by `new`. Run on a function whose dead
/// code is gone.
pub fn dead_guards(f: &Func) -> Vec<Val> {
    quiet(f).0
}

/// [`dead_guards`], and the unguarded vector writes ([`Func::plain_writes`], as machine
/// offset and VGPR) whose value only the lanes that reach the write observe.
///
/// Such a write has no select in the lane form. A translation that keeps the lanes of a wave
/// together (a console wave run as two host waves, a branch the wave takes as one) runs the
/// instruction in lanes that did not take its path and guards it there with their EXEC bit:
/// that guard's select is not needed either. **Proof obligation**: observed(value) ∧
/// ¬reach(block) is unsatisfiable, and the value is made in the writing block (not a copy
/// of an older one, whose other readers this analysis would not tell apart).
pub fn quiet(f: &Func) -> (Vec<Val>, Vec<(u32, u8)>) {
    if f.guard_writes.is_empty() && f.plain_writes.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut b = Bdd::new();
    // The lanes that reach each block: over forward edges (a loop header's condition is
    // its entry's, which holds in every later turn too).
    let n = f.blocks.len();
    let mut reach = vec![F; n];
    reach[0] = T;
    for at in 0..n {
        let r = reach[at];
        match f.blocks[at].term {
            Term::Return => {}
            Term::Jump(t) => {
                if t > at {
                    reach[t] = b.or(reach[t], r);
                }
            }
            Term::Branch { cond, taken, not_taken } => {
                let c = b.value(f, cond);
                let (yes, no) = if taken == not_taken { (r, r) } else { (b.and(r, c), {
                    let nc = b.not(c);
                    b.and(r, nc)
                }) };
                if taken > at {
                    reach[taken] = b.or(reach[taken], yes);
                }
                if not_taken > at {
                    reach[not_taken] = b.or(reach[not_taken], no);
                }
            }
        }
    }
    // A block only a back edge enters (none in reducible code) is reached by any lane.
    for at in 1..n {
        if reach[at] == F && !f.blocks[at].preds.is_empty() {
            reach[at] = T;
        }
    }
    let mut seen = vec![F; f.insts.len()];
    loop {
        let mut changed = false;
        fn need(seen: &mut [u32], b: &mut Bdd, v: Val, lanes: u32, changed: &mut bool) {
            let old = seen[v.0 as usize];
            let new = b.or(old, lanes);
            if new != old {
                seen[v.0 as usize] = new;
                *changed = true;
            }
        }
        for at in (0..n).rev() {
            let r = reach[at];
            if let Term::Branch { cond, .. } = f.blocks[at].term {
                need(&mut seen, &mut b, cond, r, &mut changed);
            }
            for &v in f.blocks[at].insts.iter().rev() {
                let i = f.inst(v);
                let own = seen[v.0 as usize];
                match &i.op {
                    Op::RawStore(_) => {
                        let g = b.value(f, i.args[3]);
                        let lanes = b.and(r, g);
                        for &a in &i.args[..3] {
                            need(&mut seen, &mut b, a, lanes, &mut changed);
                        }
                        need(&mut seen, &mut b, i.args[3], r, &mut changed);
                    }
                    Op::Unknown { cross: true, .. } | Op::Wave(_) => {
                        for &a in &i.args {
                            need(&mut seen, &mut b, a, T, &mut changed);
                        }
                    }
                    // Of its own lane only: where it runs (an effect), or where its result
                    // is observed.
                    Op::Unknown { effect, .. } => {
                        let lanes = if *effect {
                            match f.unknown_guards.get(&v) {
                                Some(&g) => {
                                    let g = b.value(f, g);
                                    b.and(r, g)
                                }
                                None => r,
                            }
                        } else {
                            own
                        };
                        if lanes == F {
                            continue;
                        }
                        for &a in &i.args {
                            need(&mut seen, &mut b, a, lanes, &mut changed);
                        }
                    }
                    Op::Select => {
                        if own == F {
                            continue;
                        }
                        let c = b.value(f, i.args[0]);
                        let (yes, no) = (b.and(own, c), {
                            let nc = b.not(c);
                            b.and(own, nc)
                        });
                        need(&mut seen, &mut b, i.args[0], own, &mut changed);
                        need(&mut seen, &mut b, i.args[1], yes, &mut changed);
                        need(&mut seen, &mut b, i.args[2], no, &mut changed);
                    }
                    Op::Phi => {
                        if own == F {
                            continue;
                        }
                        for (k, &a) in i.args.iter().enumerate() {
                            let back = f.blocks[at].preds.get(k).is_none_or(|&p| p >= at);
                            need(&mut seen, &mut b, a, if back { T } else { own }, &mut changed);
                        }
                    }
                    _ => {
                        if own == F {
                            continue;
                        }
                        for &a in &i.args {
                            need(&mut seen, &mut b, a, own, &mut changed);
                        }
                    }
                }
            }
        }
        if b.overflow {
            GAVE_UP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return (Vec::new(), Vec::new());
        }
        if !changed {
            break;
        }
    }
    let mut dead = Vec::new();
    for &(v, _, _) in &f.guard_writes {
        let i = f.inst(v);
        if i.op != Op::Select || i.block == usize::MAX || !f.blocks[i.block].insts.contains(&v) {
            continue;
        }
        let g = b.value(f, i.args[0]);
        let outside = b.not(g);
        if b.and(seen[v.0 as usize], outside) == F {
            dead.push(v);
        }
    }
    let mut plain = Vec::new();
    for &(v, block, offset, reg) in &f.plain_writes {
        if f.inst(v).block != block {
            continue;
        }
        let outside = b.not(reach[block]);
        if b.and(seen[v.0 as usize], outside) == F {
            plain.push((offset, reg));
        }
    }
    if b.overflow { (Vec::new(), Vec::new()) } else { (dead, plain) }
}
