//! [`super::opt::TYPES`]: joins, selects and moves between lanes carried in the type their
//! values are made and read as.
//!
//! The lowering keeps every register dword as an `i32`, so a float that crosses a join or
//! a guard goes there as bits and comes back: `bitcast` to `i32`, `phi` or `select` of
//! `i32`, `bitcast` to `float`. A web of joins and selects that pass one another's values
//! along is made `float` when that leaves fewer casts than it has: the values entering it
//! that were floats enter as they were, the casts of its results back to floats go, and a
//! reader that wants the bits gets one cast per result. Joins and selects move bits without
//! looking at them (and so do the moves between lanes), so every value is the same, NaNs
//! included.
//!
//! The reads whose result type is a choice (a constant buffer's row, a raw buffer's dwords)
//! are made in the type more of their dwords are read as, the same way: the same bytes are
//! read whatever the type says.

use std::collections::HashMap;

use super::opt::map_operands;
use super::{Cast, Const, Module, Op, Ty, TypeDef, V, for_each_operand};

/// The reads whose result type is a choice: a function, its twin of the other dword type,
/// the twin's result struct, and whether the struct ends in a status dword.
const LOADS: [(&str, &str, &str, bool); 2] = [
    ("dx.op.cbufferLoadLegacy.i32", "dx.op.cbufferLoadLegacy.f32", "dx.types.CBufRet.f32", false),
    ("dx.op.rawBufferLoad.f32", "dx.op.rawBufferLoad.i32", "dx.types.ResRet.i32", true),
];

/// The moves of a value between lanes, which take any 32-bit type alike.
const MOVES: [&str; 4] = [
    "dx.op.quadOp.i32",
    "dx.op.quadReadLaneAt.i32",
    "dx.op.waveReadLaneAt.i32",
    "dx.op.waveReadLaneFirst.i32",
];

/// Union-find root of `x`.
fn root(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[parent[x as usize] as usize];
        parent[x as usize] = p;
        x = p;
    }
    x
}

impl Module {
    /// The data operands of a join, a select (not its condition) or a move between lanes
    /// (its value, not the lane).
    fn carried(op: &Op) -> Vec<V> {
        match op {
            Op::Phi(inc) => inc.iter().map(|x| x.0).collect(),
            Op::Select(_, t, f) => vec![*t, *f],
            Op::Call(_, args) => vec![args[1]],
            _ => Vec::new(),
        }
    }

    /// `v` is `bitcast` of a value of type `from`: that value.
    fn cast_from(&self, v: V, from: Ty) -> Option<V> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) if self.type_of(x) == from => Some(x),
            _ => None,
        }
    }

    /// Retypes the reads and the webs where it pays (see the module). Returns whether any
    /// was.
    pub(super) fn retype(&mut self) -> bool {
        let loads = self.retype_loads();
        self.retype_webs() | loads
    }

    /// [`LOADS`]: a read whose every reader takes a dword out of it is made in the other
    /// type when more of its dwords are cast to that type than read as they are.
    fn retype_loads(&mut self) -> bool {
        let (Some(i32t), Some(f32t)) = (
            self.type_ids.get(&TypeDef::Int(32)).map(|&t| Ty(t)),
            self.type_ids.get(&TypeDef::Float).map(|&t| Ty(t)),
        ) else {
            return false;
        };
        let reached = self.reached();
        let n = self.insts.len();
        // Readers of every value, and the values branches read.
        let mut readers: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut placed = vec![false; n];
        let mut in_term = vec![false; n];
        for blk in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]).map(|x| x.1) {
            for &i in blk.phis.iter().chain(&blk.body) {
                placed[i as usize] = true;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        readers[j as usize].push(i);
                    }
                });
            }
            if let Some(super::Term::CondBr(V::Inst(j), ..)) = blk.term {
                in_term[j as usize] = true;
            }
        }
        let is_cast_to = |m: &Module, r: u32, ty: Ty| {
            let r = &m.insts[r as usize];
            matches!(r.op, Op::Cast(Cast::Bitcast, _)) && r.ty == ty
        };
        let mut changed = false;
        for (from, to, to_ret, status) in LOADS {
            let Some(&f) = self.func_ids.get(from) else { continue };
            let (from_dword, to_dword) = if from.ends_with(".i32") { (i32t, f32t) } else { (f32t, i32t) };
            let mut twin: Option<(u32, Ty)> = None;
            for i in 0..n {
                let Op::Call(g, _) = &self.insts[i].op else { continue };
                if *g != f || !placed[i] || in_term[i] {
                    continue;
                }
                // Its extracts of dwords (not of a status), and whether each is read other
                // than by a cast to the other type.
                let (mut gone, mut come) = (0usize, 0usize);
                let mut extracts = Vec::new();
                let mut plain = true;
                for &e in &readers[i] {
                    let inst = &self.insts[e as usize];
                    if !matches!(inst.op, Op::Extract(..)) {
                        plain = false;
                        break;
                    }
                    if inst.ty != from_dword {
                        continue;
                    }
                    let casts = readers[e as usize].iter().filter(|&&r| is_cast_to(self, r, to_dword)).count();
                    let others = readers[e as usize].len() > casts || in_term[e as usize];
                    gone += casts;
                    come += usize::from(others);
                    extracts.push((e, others));
                }
                if !plain || gone <= come {
                    continue;
                }
                let (twin_f, twin_ret) = *twin.get_or_insert_with(|| {
                    let TypeDef::Func(_, params) = self.types[self.funcs[f as usize].ty.0 as usize].clone() else {
                        unreachable!("a function's type")
                    };
                    let mut fields = vec![to_dword; 4];
                    if status {
                        fields.push(i32t);
                    }
                    let ret = self.named_struct(to_ret, fields);
                    let fty = self.func_ty(ret, params);
                    self.ptr(fty);
                    let attr = self.funcs[f as usize].attr;
                    let V::Func(t) = self.function(to, fty, attr, false) else { unreachable!() };
                    (t, ret)
                });
                changed = true;
                let inst = &mut self.insts[i];
                inst.ty = twin_ret;
                if let Op::Call(g, _) = &mut inst.op {
                    *g = twin_f;
                }
                for (e, others) in extracts {
                    self.insts[e as usize].ty = to_dword;
                    if !others {
                        continue;
                    }
                    // The bits as the other readers had them, right after the extract.
                    let c = self.insts.len() as u32;
                    self.insts.push(super::Inst { ty: from_dword, op: Op::Cast(Cast::Bitcast, V::Inst(e)) });
                    let blk = self.blocks.iter_mut().find(|b| b.body.contains(&e)).expect("a placed extract");
                    let place = blk.body.iter().position(|&x| x == e).unwrap() + 1;
                    blk.body.insert(place, c);
                    for &r in &readers[e as usize] {
                        if is_cast_to(self, r, to_dword) {
                            continue;
                        }
                        map_operands(&mut self.insts[r as usize].op, |v| if v == V::Inst(e) { V::Inst(c) } else { v });
                    }
                    for blk in &mut self.blocks {
                        if let Some(super::Term::CondBr(cv, t, f)) = blk.term
                            && cv == V::Inst(e)
                        {
                            blk.term = Some(super::Term::CondBr(V::Inst(c), t, f));
                        }
                    }
                }
            }
        }
        changed
    }

    /// The joins and selects (see the module).
    fn retype_webs(&mut self) -> bool {
        let (Some(i32t), Some(f32t)) = (
            self.type_ids.get(&TypeDef::Int(32)).map(|&t| Ty(t)),
            self.type_ids.get(&TypeDef::Float).map(|&t| Ty(t)),
        ) else {
            return false;
        };
        let reached = self.reached();
        let n = self.insts.len();
        // The moves between lanes of `i32`s and their `float` twins.
        let mut twins: HashMap<u32, u32> = HashMap::new();
        for name in MOVES {
            let Some(&f) = self.func_ids.get(name) else { continue };
            let TypeDef::Func(_, mut params) = self.types[self.funcs[f as usize].ty.0 as usize].clone() else {
                unreachable!("a function's type")
            };
            params[1] = f32t;
            let fty = self.func_ty(f32t, params);
            self.ptr(fty);
            let attr = self.funcs[f as usize].attr;
            let twin = name.replace(".i32", ".f32");
            let V::Func(t) = self.function(&twin, fty, attr, false) else { unreachable!() };
            twins.insert(f, t);
        }
        // Where each instruction is: (block, place in the body; `usize::MAX` for a join).
        let mut at: Vec<Option<(usize, usize)>> = vec![None; n];
        let mut web = vec![false; n];
        for (b, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                at[p as usize] = Some((b, usize::MAX));
                web[p as usize] = self.insts[p as usize].ty == i32t;
            }
            for (k, &i) in blk.body.iter().enumerate() {
                at[i as usize] = Some((b, k));
                let inst = &self.insts[i as usize];
                web[i as usize] = inst.ty == i32t
                    && match &inst.op {
                        Op::Select(..) => true,
                        Op::Call(f, _) => twins.contains_key(f),
                        _ => false,
                    };
            }
        }
        // A move whose lane is a member's value stays as it is (its lane is no data).
        loop {
            let mut again = false;
            for i in 0..n {
                if let (true, Op::Call(_, args)) = (web[i], &self.insts[i].op)
                    && args[2..].iter().any(|&v| matches!(v, V::Inst(j) if web[j as usize]))
                {
                    web[i] = false;
                    again = true;
                }
            }
            if !again {
                break;
            }
        }
        // Uses of every value (by instructions and branch conditions), and the webs.
        let mut uses = vec![0u32; n];
        let mut parent: Vec<u32> = (0..n as u32).collect();
        for blk in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]).map(|x| x.1) {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        uses[j as usize] += 1;
                    }
                });
                if web[i as usize] {
                    for v in Self::carried(&self.insts[i as usize].op) {
                        if let V::Inst(j) = v
                            && web[j as usize]
                        {
                            let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                            parent[a as usize] = b;
                        }
                    }
                }
            }
            if let Some(super::Term::CondBr(V::Inst(j), ..)) = blk.term {
                uses[j as usize] += 1;
            }
        }
        let roots: Vec<u32> = (0..n as u32).map(|i| root(&mut parent, i)).collect();
        // Per web: its members, the values entering it, its results read as bits and the
        // casts of its results to floats.
        #[derive(Default)]
        struct Web {
            members: Vec<u32>,
            /// Values entering the web from outside, with the uses the web makes of each.
            entering: HashMap<V, u32>,
            read_as_bits: Vec<u32>,
            casts_out: u32,
        }
        let mut webs: HashMap<u32, Web> = HashMap::new();
        for i in 0..n as u32 {
            if web[i as usize] {
                let w = webs.entry(roots[i as usize]).or_default();
                w.members.push(i);
                for v in Self::carried(&self.insts[i as usize].op) {
                    if !matches!(v, V::Inst(j) if web[j as usize]) {
                        *w.entering.entry(v).or_default() += 1;
                    }
                }
            }
        }
        // Readers of members from outside the webs (a member reads members only as data:
        // conditions are `i1`, and a move whose lane is a member's value is none).
        let mut bits_read = vec![false; n];
        for blk in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]).map(|x| x.1) {
            for &i in blk.phis.iter().chain(&blk.body) {
                if web[i as usize] {
                    continue;
                }
                let inst = &self.insts[i as usize];
                let cast = matches!(inst.op, Op::Cast(Cast::Bitcast, _)) && inst.ty == f32t;
                for_each_operand(&inst.op, |v| {
                    if let V::Inst(j) = v
                        && web[j as usize]
                    {
                        if cast {
                            webs.get_mut(&roots[j as usize]).unwrap().casts_out += 1;
                        } else {
                            bits_read[j as usize] = true;
                        }
                    }
                });
            }
        }
        for w in webs.values_mut() {
            w.read_as_bits = w.members.iter().copied().filter(|&m| bits_read[m as usize]).collect();
        }
        let mut changed = false;
        let mut inserts: Vec<(usize, usize, u32)> = Vec::new();
        let mut entry_cast: HashMap<V, V> = HashMap::new();
        let mut keys: Vec<u32> = webs.keys().copied().collect();
        keys.sort_unstable();
        for key in keys {
            let w = &webs[&key];
            // Casts that go: those of results to floats, and those entering whose every use
            // is the web's. Casts that come: one per entering value that is no float (nor a
            // constant), one per result read as bits.
            let mut gone = w.casts_out;
            let mut come = w.read_as_bits.len() as u32;
            // A value from a block the entry does not reach (a join's edge from one) has no
            // place to cast it after: such a web stays.
            if w.entering.keys().any(|&v| {
                matches!(v, V::Inst(j) if at[j as usize].is_none()) && self.cast_from(v, f32t).is_none()
            }) {
                continue;
            }
            for (&v, &count) in &w.entering {
                if self.cast_from(v, f32t).is_some() {
                    let V::Inst(j) = v else { unreachable!() };
                    gone += u32::from(uses[j as usize] == count);
                } else if !matches!(v, V::Const(_)) && !entry_cast.contains_key(&v) {
                    come += 1;
                }
            }
            if gone <= come {
                continue;
            }
            changed = true;
            let members = w.members.clone();
            let read_as_bits = w.read_as_bits.clone();
            let entering: Vec<V> = w.entering.keys().copied().collect();
            // The float of each entering value.
            let mut float_of: HashMap<V, V> = HashMap::new();
            for v in entering {
                let f = if let Some(x) = self.cast_from(v, f32t) {
                    x
                } else if let V::Const(c) = v {
                    match self.consts[c as usize].1 {
                        Const::Int(x) => self.f32(x as u32),
                        _ => self.undef(f32t),
                    }
                } else if let Some(&f) = entry_cast.get(&v) {
                    f
                } else {
                    let c = self.insts.len() as u32;
                    self.insts.push(super::Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, v) });
                    let V::Inst(j) = v else { unreachable!("a global or function in a join") };
                    let (b, k) = at[j as usize].expect("a reached definition");
                    inserts.push((b, if k == usize::MAX { 0 } else { k + 1 }, c));
                    entry_cast.insert(v, V::Inst(c));
                    V::Inst(c)
                };
                float_of.insert(v, f);
            }
            let is_member = |v: V| matches!(v, V::Inst(j) if web[j as usize]);
            for &m in &members {
                let inst = &mut self.insts[m as usize];
                inst.ty = f32t;
                match &mut inst.op {
                    Op::Phi(inc) => {
                        for x in inc.iter_mut() {
                            if !is_member(x.0) {
                                x.0 = float_of[&x.0];
                            }
                        }
                    }
                    Op::Select(_, t, f) => {
                        if !is_member(*t) {
                            *t = float_of[t];
                        }
                        if !is_member(*f) {
                            *f = float_of[f];
                        }
                    }
                    Op::Call(f, args) => {
                        *f = twins[f];
                        if !is_member(args[1]) {
                            args[1] = float_of[&args[1]];
                        }
                    }
                    _ => unreachable!(),
                }
            }
            // Readers outside the web: a cast to float reads the member as it is now (a cast
            // of a float to a float, which the fold removes); others read its bits.
            let mut bits: HashMap<u32, V> = HashMap::new();
            for &m in &read_as_bits {
                let c = self.insts.len() as u32;
                self.insts.push(super::Inst { ty: i32t, op: Op::Cast(Cast::Bitcast, V::Inst(m)) });
                let (b, k) = at[m as usize].expect("a reached member");
                inserts.push((b, if k == usize::MAX { 0 } else { k + 1 }, c));
                bits.insert(m, V::Inst(c));
            }
            for b in 0..self.blocks.len() {
                let ids: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
                for i in ids {
                    let inst = &mut self.insts[i as usize];
                    if web[i as usize] || matches!(inst.op, Op::Cast(Cast::Bitcast, _)) && inst.ty == f32t {
                        continue;
                    }
                    map_operands(&mut inst.op, |v| match v {
                        V::Inst(j) => bits.get(&j).copied().unwrap_or(v),
                        _ => v,
                    });
                }
            }
        }
        if !inserts.is_empty() {
            // Later places first, so earlier ones keep their meaning; the same place in the
            // order made.
            inserts.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
            for (b, k, c) in inserts {
                self.blocks[b].body.insert(k, c);
            }
        }
        changed
    }
}
