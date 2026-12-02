//! Console code to the semantic IR ([`crate::sir`]).
//!
//! Reused from `victory-shader`, and why:
//! * the instruction decoder and the register-level SSA (`gfx10`, `ir`, `spill`): decoding
//!   and register renaming are not what is in question, and the old translator's tests pin
//!   them;
//! * the lane view of control flow (`structure`): which mask a branch or a vector write goes
//!   by, as a boolean of the lane. It is the proof that a lane can decide alone, and both
//!   translators need the same one to be comparable;
//! * descriptor tracing (`resource`) and the I/O raise (`io`): where a descriptor and an
//!   input come from in the host's binding scheme.
//!
//! New here: every instruction becomes typed operations of the lane, floats stay floats,
//! and what has no plain equal on a target stays one node. What this prototype does not
//! lift becomes [`Op::Poison`]: the program is refused only if such a value is still needed
//! once dead code is gone, or at once when the instruction has an effect.

use std::collections::HashMap;

use victory_shader::emit::UserData;
use victory_shader::gfx10::{Fields, NULL, Operand, Valu};
use victory_shader::ir::{Exit, Inst, Program, Reg, Value};
use victory_shader::resource::{Resources, Role, Site, Source};
use victory_shader::structure::{Atom, Bool, LaneExit, Structured};
use victory_shader::{HwStage, NativeProgram, RootType, ShaderError, io, spill};

use crate::sir::{Addressing, BOOL, F32, FPred, Func, I32, IPred, Input, Op, Term, Ty, Val};

/// A program lifted, and how much of it the prototype's operations cover.
pub struct Lifted {
    pub func: Func,
    /// Machine instructions with a lifting rule, and all of them.
    pub covered: usize,
    pub total: usize,
    /// Survey: the instructions without a rule, by name.
    pub missing: std::collections::BTreeMap<&'static str, usize>,
}

fn unsupported(inst: &Inst, what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: inst.machine.offset, what }
}

/// The 32-bit value of an inline constant operand.
fn inline(code: u8) -> Option<u32> {
    let f = |f: f32| Some(f.to_bits());
    match code {
        128..=192 => Some(u32::from(code) - 128),
        193..=208 => Some((192 - i32::from(code)) as u32),
        240 => f(0.5),
        241 => f(-0.5),
        242 => f(1.0),
        243 => f(-1.0),
        244 => f(2.0),
        245 => f(-2.0),
        246 => f(4.0),
        247 => f(-4.0),
        248 => Some(0x3E22_F983),
        _ => None,
    }
}

struct Lifter<'a> {
    native: &'a NativeProgram,
    p: &'a Program,
    st: &'a Structured,
    res: &'a Resources,
    f: Func,
    /// IR block to ours.
    block: Vec<Option<usize>>,
    cur: usize,
    vals: HashMap<Value, Val>,
    /// The lane's bit of a compare result, by the value of its low dword.
    bits: HashMap<Value, Val>,
    bools: HashMap<(usize, Bool), Val>,
    mask_phis: HashMap<Value, Val>,
    pending_masks: Vec<(Val, usize, Value)>,
    phi_at: HashMap<Value, usize>,
    consts: HashMap<(Ty, u64), Val>,
    inputs: HashMap<Input, Val>,
    covered: usize,
    /// Survey: nothing is refused ([`survey`]).
    survey: bool,
    /// The instruction being lifted.
    site: Site,
    /// Survey: instructions without a rule, by name.
    missing: std::collections::BTreeMap<&'static str, usize>,
}

/// Lifts a compute program whose earlier stages ran.
pub fn lift(
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
    io: &io::Io,
    res: &Resources,
) -> Result<Lifted, ShaderError> {
    lift_with(native, p, st, io, res, false)
}

/// [`lift`] that refuses nothing: an instruction without a rule becomes [`Op::Unknown`]
/// (its results unknown values, its effect kept), so the analyses and rules can be measured
/// over a whole real program the prototype cannot translate yet. Not for code generation.
pub fn survey(
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
    io: &io::Io,
    res: &Resources,
) -> Result<Lifted, ShaderError> {
    lift_with(native, p, st, io, res, true)
}

fn lift_with(
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
    io: &io::Io,
    res: &Resources,
    survey: bool,
) -> Result<Lifted, ShaderError> {
    let victory_shader::native::StageIo::Cs(cs) = &native.io else {
        return Err(ShaderError::Unsupported { offset: 0, what: "a stage other than compute (prototype)" });
    };
    if native.stage != HwStage::Cs {
        return Err(ShaderError::Unsupported { offset: 0, what: "a stage other than compute (prototype)" });
    }
    if !st.wide.is_empty() && !survey {
        return Err(ShaderError::Unsupported { offset: 0, what: "branches the wave takes together (prototype)" });
    }
    let order = rpo(p);
    let mut block = vec![None; p.blocks.len()];
    let mut f = Func { threads: cs.threads, ..Func::default() };
    for (n, &b) in order.iter().enumerate() {
        block[b] = Some(n);
        f.blocks.push(crate::sir::Block { insts: Vec::new(), preds: Vec::new(), term: Term::Return });
    }
    let mut l = Lifter {
        native,
        p,
        st,
        res,
        f,
        block,
        cur: 0,
        vals: HashMap::new(),
        bits: HashMap::new(),
        bools: HashMap::new(),
        mask_phis: HashMap::new(),
        pending_masks: Vec::new(),
        phi_at: HashMap::new(),
        consts: HashMap::new(),
        inputs: HashMap::new(),
        covered: 0,
        survey,
        site: (0, 0),
        missing: Default::default(),
    };
    for (b, blk) in p.blocks.iter().enumerate() {
        for phi in &blk.phis {
            l.phi_at.insert(phi.value, b);
        }
    }
    l.entry(io);
    let mut phis = Vec::new();
    for &b in &order {
        let me = l.block[b].expect("reachable");
        l.cur = me;
        l.f.blocks[me].preds = p.blocks[b].preds.iter().filter_map(|&q| l.block[q]).collect();
        for (i, phi) in p.blocks[b].phis.iter().enumerate() {
            let ty = if phi.reg == Reg::Scc { BOOL } else { I32 };
            let v = l.f.add_phi(me, ty);
            l.vals.insert(phi.value, v);
            phis.push((v, b, i));
        }
        for i in 0..p.blocks[b].insts.len() {
            l.inst(b, i)?;
        }
        l.exit(b);
    }
    for (v, b, i) in phis {
        let phi = &p.blocks[b].phis[i];
        let ty = l.f.ty(v);
        let mut args = Vec::new();
        for (k, &q) in p.blocks[b].preds.iter().enumerate() {
            let Some(pred) = l.block[q] else { continue };
            l.cur = pred;
            let a = l.get(phi.args[k]);
            args.push(if ty == BOOL { l.as_bool(a) } else { l.as_i(a) });
        }
        l.f.insts[v.0 as usize].args = args;
    }
    while let Some((v, b, id)) = l.pending_masks.pop() {
        let incoming = l.st.phi_masks.get(&id).cloned().unwrap_or_default();
        let mut args = Vec::new();
        for (k, &q) in p.blocks[b].preds.iter().enumerate() {
            let Some(pred) = l.block[q] else { continue };
            let a = match incoming.get(k) {
                Some(&m) => l.boolean(m, pred),
                None => l.poison("a lane-mask join without its masks"),
            };
            args.push(a);
        }
        l.f.insts[v.0 as usize].args = args;
    }
    let total = p.blocks.iter().map(|b| b.insts.len()).sum();
    Ok(Lifted { func: l.f, covered: l.covered, total, missing: l.missing })
}

fn rpo(p: &Program) -> Vec<usize> {
    let mut seen = vec![false; p.blocks.len()];
    let mut post = Vec::new();
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, i) = *top;
        top.1 += 1;
        match p.blocks[b].exit.successors().get(i) {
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

impl Lifter<'_> {
    // ---- leaves ----

    fn leaf(&mut self, op: Op, ty: Ty) -> Val {
        self.f.raw(crate::sir::Inst { op, ty, args: Vec::new(), block: usize::MAX })
    }

    fn k(&mut self, ty: Ty, k: u64) -> Val {
        if let Some(&v) = self.consts.get(&(ty, k)) {
            return v;
        }
        let v = self.leaf(Op::Const(k), ty);
        self.consts.insert((ty, k), v);
        v
    }

    fn i(&mut self, k: u32) -> Val {
        self.k(I32, u64::from(k))
    }

    fn fk(&mut self, k: f32) -> Val {
        self.k(F32, u64::from(k.to_bits()))
    }

    fn poison(&mut self, why: &'static str) -> Val {
        if self.survey {
            return self.leaf(Op::Unknown { what: why, effect: false, cross: true }, I32);
        }
        self.leaf(Op::Poison(why), I32)
    }

    /// An instruction with an effect and no rule: refused, or in a survey kept as an
    /// unknown effect of what it reads.
    fn refuse(&mut self, inst: &Inst, why: &'static str) -> Result<bool, ShaderError> {
        if !self.survey {
            return Err(unsupported(inst, why));
        }
        let args: Vec<Val> = inst.reads.iter().filter_map(|(_, v)| self.vals.get(v).copied()).collect();
        let cross = crosses_lanes(inst);
        let guard = self.st.guards[self.site.0][self.site.1].map(|g| self.boolean(g, self.cur));
        let u = self.f.add(self.cur, Op::Unknown { what: inst.name(), effect: true, cross }, Ty::Void, args);
        if let (Some(g), false) = (guard, cross) {
            self.f.unknown_guards.insert(u, g);
        }
        Ok(false)
    }

    fn input(&mut self, input: Input) -> Val {
        if let Some(&v) = self.inputs.get(&input) {
            return v;
        }
        let v = self.leaf(Op::Input(input), I32);
        self.inputs.insert(input, v);
        v
    }

    fn entry(&mut self, io: &io::Io) {
        let known: HashMap<Value, io::Input> = io.inputs.iter().copied().collect();
        let first = if spill::is_spilled(self.native) { 16 } else { 0 };
        let params: HashMap<Value, (usize, u32)> = self.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect();
        for &(reg, v) in &self.p.inputs {
            let val = if let Some(&(param, dword)) = params.get(&v) {
                let rp = self.native.layout[param];
                match rp.root {
                    RootType::ResourceHeap | RootType::SamplerHeap => self.i(0),
                    RootType::Constants | RootType::Table => {
                        let index = u32::from(rp.user_data) + dword - first;
                        if !self.f.user_data.iter().any(|u| u.index == index) {
                            self.f.user_data.push(UserData { index, slot: rp.slot, root: rp.root, dword });
                        }
                        self.input(Input::UserData(index))
                    }
                    _ => self.poison("a root descriptor read as a number"),
                }
            } else {
                match (reg, known.get(&v)) {
                    (_, Some(&io::Input::ThreadIdInGroup(c))) => self.input(Input::ThreadId(c)),
                    (_, Some(&io::Input::GroupId(c))) => self.input(Input::GroupId(c)),
                    (_, Some(_)) => self.poison("an input of another kind"),
                    (Reg::S(n), None) if n <= 105 && io.initialized_sgprs.is_some_and(|k| n >= k) => {
                        self.leaf(Op::Undef, I32)
                    }
                    (Reg::V(_), None) => self.leaf(Op::Undef, I32),
                    (Reg::Scc, None) => self.leaf(Op::Undef, BOOL),
                    _ => self.poison("a hardware register on entry"),
                }
            };
            self.vals.insert(v, val);
        }
    }

    // ---- typed views ----

    fn get(&mut self, v: Value) -> Val {
        match self.vals.get(&v) {
            Some(&x) => x,
            None => self.poison("a value the prototype does not lift"),
        }
    }

    fn add(&mut self, op: Op, ty: Ty, args: &[Val]) -> Val {
        self.f.add(self.cur, op, ty, args.to_vec())
    }

    fn as_i(&mut self, v: Val) -> Val {
        match self.f.ty(v) {
            t if t == I32 => v,
            t if t == BOOL => self.add(Op::ZExt, I32, &[v]),
            _ => match self.f.inst(v) {
                crate::sir::Inst { op: Op::Float, args, .. } => args[0],
                crate::sir::Inst { op: Op::Const(k), .. } => {
                    let k = *k as u32;
                    self.i(k)
                }
                _ => self.add(Op::Bits, I32, &[v]),
            },
        }
    }

    fn as_f(&mut self, v: Val) -> Val {
        if self.f.ty(v) == F32 {
            return v;
        }
        let v = self.as_i(v);
        match self.f.inst(v) {
            crate::sir::Inst { op: Op::Bits, args, .. } => args[0],
            crate::sir::Inst { op: Op::Const(k), .. } => {
                let k = *k;
                self.k(F32, k)
            }
            _ => self.add(Op::Float, F32, &[v]),
        }
    }

    fn as_bool(&mut self, v: Val) -> Val {
        if self.f.ty(v) == BOOL {
            return v;
        }
        let (v, zero) = (self.as_i(v), self.i(0));
        self.add(Op::ICmp(IPred::Ne), BOOL, &[v, zero])
    }

    // ---- lane booleans ----

    /// The lane's value of `b`, computed in our block `at`.
    fn boolean(&mut self, b: Bool, at: usize) -> Val {
        if b == Bool::TRUE || b == Bool::FALSE {
            return self.k(BOOL, u64::from(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(at, b)) {
            return v;
        }
        let (atom, lo, hi) = self.st.bools.node(b).expect("not a constant");
        let saved = std::mem::replace(&mut self.cur, at);
        let a = self.atom(atom);
        let v = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => self.add(Op::Not, BOOL, &[a]),
            (Bool::FALSE, h) => {
                let h = self.boolean(h, at);
                self.add(Op::And, BOOL, &[a, h])
            }
            (l, Bool::TRUE) => {
                let l = self.boolean(l, at);
                self.add(Op::Or, BOOL, &[a, l])
            }
            (l, h) => {
                let (l, h) = (self.boolean(l, at), self.boolean(h, at));
                self.add(Op::Select, BOOL, &[a, h, l])
            }
        };
        self.cur = saved;
        self.bools.insert((at, b), v);
        v
    }

    fn atom(&mut self, atom: Atom) -> Val {
        match atom {
            Atom::Lane(v) => match self.bits.get(&v) {
                Some(&x) => x,
                None => self.poison("a lane mask from an instruction the prototype does not lift"),
            },
            Atom::Uniform(v) => {
                let x = self.get(v);
                self.as_bool(x)
            }
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return v;
                }
                let Some(&b) = self.phi_at.get(&id) else {
                    return self.poison("a lane-mask join without a phi");
                };
                let Some(me) = self.block[b] else {
                    return self.poison("an unreachable join");
                };
                let v = self.f.add_phi(me, BOOL);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, id));
                v
            }
            Atom::Quad(_) => self.poison("a quad mask in a compute program"),
            Atom::Opaque(v) if self.survey => {
                let x = self.get(v);
                self.add(Op::Unknown { what: "an opaque lane mask", effect: false, cross: true }, BOOL, &[x])
            }
            Atom::Opaque(_) => self.poison("an opaque lane mask"),
            Atom::Constant(_) => self.poison("a constant lane mask"),
        }
    }

    // ---- control ----

    fn exit(&mut self, b: usize) {
        let me = self.block[b].expect("reachable");
        self.cur = me;
        let to = |l: &Self, t: usize| l.block[t].expect("reachable");
        let term = match self.st.exits[b] {
            LaneExit::Jump(t) => Term::Jump(to(self, t)),
            LaneExit::Branch { when, taken, not_taken } => {
                let cond = self.boolean(when, me);
                Term::Branch { cond, taken: to(self, taken), not_taken: to(self, not_taken) }
            }
            LaneExit::End => Term::Return,
            LaneExit::Indirect => {
                // (refused when lifted: an indirect exit has no target here)
                let cond = self.poison("an indirect jump");
                Term::Branch { cond, taken: me, not_taken: me }
            }
        };
        debug_assert!(!matches!(self.p.blocks[b].exit, Exit::Indirect) || matches!(term, Term::Branch { .. }));
        self.f.blocks[me].term = term;
    }

    // ---- instructions ----

    fn inst(&mut self, b: usize, i: usize) -> Result<(), ShaderError> {
        let inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        self.f.at = inst.machine.offset as u32;
        self.site = (b, i);
        let done = match &inst.fields {
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } => match name {
                "s_barrier" | "s_sendmsg" | "s_sendmsghalt" => self.refuse(inst, "a barrier or a message (prototype)")?,
                _ => true,
            },
            // A descriptor load: its dwords are only read by the access, which takes the
            // descriptor's place in the heap ([`Self::heap_index`]).
            Fields::Smem { .. } => {
                let descriptor = self.res.descriptors.iter().any(|d| {
                    matches!(&d.source, Source::Loaded { load, .. } if *load == (b, i))
                });
                if name.contains("store") { self.refuse(inst, "a scalar store (prototype)")? } else { descriptor }
            }
            Fields::Valu(v) => self.valu(inst, v, (b, i)),
            Fields::Buffer { .. } => self.buffer(inst, (b, i))?,
            Fields::Exp { .. } => self.refuse(inst, "an export (prototype)")?,
            Fields::Ds { .. } | Fields::Image { .. } | Fields::Flat { .. } | Fields::Vintrp { .. } => {
                let reads = ["load", "read", "sample", "gather", "get_", "bvh", "interp"];
                if !reads.iter().any(|w| name.contains(w)) {
                    self.refuse(inst, "a memory or image write of a kind the prototype does not lift")?;
                }
                false
            }
        };
        if done {
            self.covered += 1;
        } else {
            *self.missing.entry(name).or_default() += 1;
        }
        // What the rule did not write is not expressible here.
        for &(reg, w) in &inst.writes {
            if self.vals.contains_key(&w) {
                continue;
            }
            let v = if self.survey {
                // Unknown, but of what the instruction reads (and of the lane's bit, for a
                // mask the rule kept as a boolean): what depends on it stays needed.
                let mut args: Vec<Val> = inst.reads.iter().filter_map(|(_, v)| self.vals.get(v).copied()).collect();
                args.extend(self.bits.get(&w).copied());
                let ty = if reg == Reg::Scc { BOOL } else { I32 };
                self.f.add(self.cur, Op::Unknown { what: name, effect: false, cross: done || crosses_lanes(inst) }, ty, args)
            } else {
                self.poison(if done { "a lane mask or a descriptor read as data" } else { name })
            };
            self.vals.insert(w, v);
            // A mask an instruction without a rule makes: the lane's bit is as unknown.
            if self.survey && !done && matches!(reg, Reg::S(_)) && !self.bits.contains_key(&w) {
                let args = self.f.inst(v).args.clone();
                let b = self.f.add(self.cur, Op::Unknown { what: name, effect: false, cross: crosses_lanes(inst) }, BOOL, args);
                self.bits.insert(w, b);
            }
        }
        Ok(())
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Val {
        match *op {
            Operand::Scalar { code: NULL, .. } => self.i(0),
            Operand::Scalar { code, .. } => match inst.read(Reg::S(code)) {
                Some(v) => self.get(v),
                None => self.poison("an unread operand"),
            },
            Operand::Vector { reg, .. } => match inst.read(Reg::V(reg)) {
                Some(v) => self.get(v),
                None => self.poison("an unread operand"),
            },
            Operand::Const(253) => match inst.read(Reg::Scc) {
                Some(v) => {
                    let x = self.get(v);
                    self.as_i(x)
                }
                None => self.poison("SCC"),
            },
            Operand::Const(c) => match inline(c) {
                Some(x) => self.i(x),
                None => self.poison("a special operand"),
            },
            Operand::Literal(x) => self.i(x),
            Operand::Attr { .. } => self.poison("an attribute operand"),
        }
    }

    fn set_scc(&mut self, inst: &Inst, v: Val) {
        if let Some(w) = inst.write(Reg::Scc) {
            self.vals.insert(w, v);
        }
    }

    fn sop(&mut self, inst: &Inst) -> bool {
        let Fields::Sop { dst, src, imm } = &inst.fields else { unreachable!() };
        let name = inst.name();
        // 64-bit scalar operations work on lane masks, which are booleans of the lane
        // here: their data is not lifted.
        let wide = |o: &Operand| matches!(o, Operand::Scalar { dwords, .. } if *dwords > 1);
        if dst.as_ref().is_some_and(wide) || src.iter().any(wide) {
            return name.ends_with("_b64") && !name.contains("bcnt") && !name.contains("ff1") && !name.contains("flbit");
        }
        // (the same for the forms that save or set EXEC: `structure` follows them)
        if name.contains("saveexec") || name.contains("wrexec") {
            return true;
        }
        let dst_reg = match dst {
            Some(Operand::Scalar { code, .. }) => Some(Reg::S(*code)),
            _ => None,
        };
        let a = src.first().map(|o| self.operand(inst, o));
        let b = src.get(1).map(|o| self.operand(inst, o));
        let simm = imm.map(|k| k as i16 as i32 as u32);
        let zero = self.i(0);
        let ne0 = |l: &mut Self, r: Val| l.add(Op::ICmp(IPred::Ne), BOOL, &[r, zero]);
        let (result, scc): (Option<Val>, Option<Val>) = match name {
            "s_mov_b32" => (a, None),
            "s_movk_i32" => (Some(self.i(simm.unwrap_or(0))), None),
            "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_addk_i32" => {
                let (x, y) = match name {
                    "s_addk_i32" => {
                        let old = dst.map(|d| self.operand(inst, &d)).expect("a destination");
                        (old, self.i(simm.unwrap_or(0)))
                    }
                    _ => (a.expect("src0"), b.expect("src1")),
                };
                let sub = name.starts_with("s_sub");
                let r = self.add(if sub { Op::Sub } else { Op::Add }, I32, &[x, y]);
                let scc = match name {
                    "s_add_u32" => self.add(Op::ICmp(IPred::Ult), BOOL, &[r, x]),
                    "s_sub_u32" => self.add(Op::ICmp(IPred::Ugt), BOOL, &[y, x]),
                    _ => {
                        // Signed overflow: the operands agree in sign (differ, for a
                        // difference) and the result's differs from the first's.
                        let p = self.add(Op::Xor, I32, &[x, y]);
                        let q = self.add(Op::Xor, I32, &[x, r]);
                        let t = if sub {
                            self.add(Op::And, I32, &[p, q])
                        } else {
                            let np = self.add(Op::Not, I32, &[p]);
                            self.add(Op::And, I32, &[np, q])
                        };
                        self.add(Op::ICmp(IPred::Slt), BOOL, &[t, zero])
                    }
                };
                (Some(r), Some(scc))
            }
            "s_mul_i32" => (Some(self.add(Op::Mul, I32, &[a.expect("src0"), b.expect("src1")])), None),
            "s_mulk_i32" => {
                let old = dst.map(|d| self.operand(inst, &d)).expect("a destination");
                let k = self.i(simm.unwrap_or(0));
                (Some(self.add(Op::Mul, I32, &[old, k])), None)
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let op = Op::MulHi { signed: name == "s_mul_hi_i32" };
                (Some(self.add(op, I32, &[a.expect("src0"), b.expect("src1")])), None)
            }
            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32"
            | "s_xnor_b32" => {
                let (x, mut y) = (a.expect("src0"), b.expect("src1"));
                if name.contains("n2") {
                    y = self.add(Op::Not, I32, &[y]);
                }
                let op = match name {
                    "s_and_b32" | "s_andn2_b32" | "s_nand_b32" => Op::And,
                    "s_or_b32" | "s_orn2_b32" | "s_nor_b32" => Op::Or,
                    _ => Op::Xor,
                };
                let mut r = self.add(op, I32, &[x, y]);
                if matches!(name, "s_nand_b32" | "s_nor_b32" | "s_xnor_b32") {
                    r = self.add(Op::Not, I32, &[r]);
                }
                (Some(r), Some(ne0(self, r)))
            }
            "s_not_b32" => {
                let r = self.add(Op::Not, I32, &[a.expect("src0")]);
                (Some(r), Some(ne0(self, r)))
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let op = match name {
                    "s_lshl_b32" => Op::Shl,
                    "s_lshr_b32" => Op::LShr,
                    _ => Op::AShr,
                };
                let r = self.add(op, I32, &[a.expect("src0"), b.expect("src1")]);
                (Some(r), Some(ne0(self, r)))
            }
            "s_brev_b32" => (Some(self.add(Op::BitRev, I32, &[a.expect("src0")])), None),
            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let (x, y) = (a.expect("src0"), b.expect("src1"));
                let (op, p) = match name {
                    "s_min_u32" => (Op::UMin, IPred::Ult),
                    "s_max_u32" => (Op::UMax, IPred::Ugt),
                    "s_min_i32" => (Op::SMin, IPred::Slt),
                    _ => (Op::SMax, IPred::Sgt),
                };
                let r = self.add(op, I32, &[x, y]);
                (Some(r), Some(self.add(Op::ICmp(p), BOOL, &[x, y])))
            }
            "s_cselect_b32" => {
                let Some(scc) = inst.read(Reg::Scc) else { return false };
                let c = self.get(scc);
                let c = self.as_bool(c);
                let (x, y) = (self.as_i(a.expect("src0")), self.as_i(b.expect("src1")));
                (Some(self.add(Op::Select, I32, &[c, x, y])), None)
            }
            "s_bfe_u32" => {
                // src1: the first bit in bits 0-4, the count in bits 16-22.
                let (x, y) = (a.expect("src0"), b.expect("src1"));
                let (k31, k16, k127) = (self.i(31), self.i(16), self.i(0x7F));
                let off = self.add(Op::And, I32, &[y, k31]);
                let w = self.add(Op::LShrPlain, I32, &[y, k16]);
                let w = self.add(Op::And, I32, &[w, k127]);
                let r = self.add(Op::Bfe { signed: false }, I32, &[x, off, w]);
                (Some(r), Some(ne0(self, r)))
            }
            _ => {
                if let Some(rest) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
                    let (x, y) = if name.starts_with("s_cmpk_") {
                        let old = dst.map(|d| self.operand(inst, &d)).or(a);
                        let k = if rest.ends_with("u32") { u32::from(imm.unwrap_or(0)) } else { simm.unwrap_or(0) };
                        (old.expect("an operand"), self.i(k))
                    } else {
                        (a.expect("src0"), b.expect("src1"))
                    };
                    let Some(p) = ipred(rest) else { return false };
                    let (x, y) = (self.as_i(x), self.as_i(y));
                    let r = self.add(Op::ICmp(p), BOOL, &[x, y]);
                    self.set_scc(inst, r);
                    return true;
                }
                return false;
            }
        };
        if let (Some(r), Some(reg)) = (result, dst_reg)
            && let Some(w) = inst.write(reg)
        {
            self.vals.insert(w, r);
        }
        if let Some(s) = scc {
            self.set_scc(inst, s);
        }
        true
    }

    fn fsrc(&mut self, inst: &Inst, v: &Valu, k: usize) -> Val {
        let Some(op) = v.src.get(k) else { return self.poison("a missing operand") };
        let x = self.operand(inst, op);
        let mut f = self.as_f(x);
        if v.abs >> k & 1 != 0 {
            f = self.add(Op::FAbs, F32, &[f]);
        }
        if v.neg >> k & 1 != 0 {
            f = self.add(Op::FNeg, F32, &[f]);
        }
        f
    }

    fn isrc(&mut self, inst: &Inst, v: &Valu, k: usize) -> Val {
        let Some(op) = v.src.get(k) else { return self.poison("a missing operand") };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
            return self.poison("integer operand modifiers");
        }
        let x = self.operand(inst, op);
        self.as_i(x)
    }

    /// The lane's write of `new` to the VGPR `reg`: where the instruction is guarded, the
    /// other lanes keep the old value.
    fn write_v(&mut self, inst: &Inst, reg: u8, new: Val, guard: Option<Val>) {
        let Some(w) = inst.write(Reg::V(reg)) else { return };
        let v = match guard {
            None => {
                self.f.plain_writes.push((new, self.cur, inst.machine.offset as u32, reg));
                new
            }
            Some(g) => {
                let old = match inst.read(Reg::V(reg)) {
                    Some(o) => self.get(o),
                    None => self.leaf(Op::Undef, I32),
                };
                let sel = if self.f.ty(new) == F32 && self.f.ty(old) == F32 {
                    self.add(Op::Select, F32, &[g, new, old])
                } else {
                    let (n, o) = (self.as_i(new), self.as_i(old));
                    self.add(Op::Select, I32, &[g, n, o])
                };
                self.f.guard_writes.push((sel, inst.machine.offset as u32, reg));
                sel
            }
        };
        self.vals.insert(w, v);
    }

    fn valu(&mut self, inst: &Inst, v: &Valu, site: Site) -> bool {
        let name = inst.name();
        if v.sdwa.is_some() || v.dpp.is_some() || v.opsel != 0 || v.opsel_hi != 0 || v.neg_hi != 0 {
            return false;
        }
        if self.res.waterfall.compares.contains(&site) {
            return false;
        }
        if let Some(rest) = name.strip_prefix("v_cmpx_").or(name.strip_prefix("v_cmp_")) {
            return self.compare(inst, v, rest);
        }
        let guard = self.st.guards[site.0][site.1].map(|g| self.boolean(g, self.cur));
        let dst = match v.dst {
            Some(Operand::Vector { reg, .. }) => reg,
            _ => return false,
        };
        let f = |l: &mut Self, k| l.fsrc(inst, v, k);
        let s = |l: &mut Self, k| l.isrc(inst, v, k);
        let acc = |l: &mut Self| match inst.read(Reg::V(dst)) {
            Some(o) => {
                let o = l.get(o);
                l.as_f(o)
            }
            None => l.poison("an accumulator"),
        };
        enum R {
            F(Val),
            I(Val),
        }
        let r = match name {
            "v_mov_b32" => {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    R::F(f(self, 0))
                } else {
                    let Some(op) = v.src.first() else { return false };
                    // (a move keeps the type of what it moves)
                    let x = self.operand(inst, op);
                    if self.f.ty(x) == F32 { R::F(x) } else { R::I(self.as_i(x)) }
                }
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32" | "v_max_f32"
            | "v_min_f32" => {
                let (a, b) = (f(self, 0), f(self, 1));
                R::F(match name {
                    "v_add_f32" => self.add(Op::FAdd, F32, &[a, b]),
                    "v_sub_f32" => self.add(Op::FSub, F32, &[a, b]),
                    "v_subrev_f32" => self.add(Op::FSub, F32, &[b, a]),
                    "v_mul_f32" => self.add(Op::FMul, F32, &[a, b]),
                    "v_mul_legacy_f32" => self.add(Op::LegacyMul, F32, &[a, b]),
                    "v_max_f32" => self.add(Op::FMax, F32, &[a, b]),
                    _ => self.add(Op::FMin, F32, &[a, b]),
                })
            }
            "v_max3_f32" | "v_min3_f32" => {
                let (a, b, c) = (f(self, 0), f(self, 1), f(self, 2));
                let op = if name == "v_max3_f32" { Op::FMax } else { Op::FMin };
                let t = self.add(op.clone(), F32, &[a, b]);
                R::F(self.add(op, F32, &[t, c]))
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                let (a, b, c) = (f(self, 0), f(self, 1), f(self, 2));
                R::F(self.add(Op::Fma, F32, &[a, b, c]))
            }
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
                let (a, b) = (f(self, 0), f(self, 1));
                let c = acc(self);
                R::F(match name {
                    "v_fmac_f32" => self.add(Op::Fma, F32, &[a, b, c]),
                    "v_mac_f32" => {
                        let m = self.add(Op::FMul, F32, &[a, b]);
                        self.add(Op::FAdd, F32, &[m, c])
                    }
                    _ => {
                        let m = self.add(Op::LegacyMul, F32, &[a, b]);
                        self.add(Op::FAdd, F32, &[m, c])
                    }
                })
            }
            "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mad_legacy_f32" => {
                let (a, b, c) = (f(self, 0), f(self, 1), f(self, 2));
                let op = if name == "v_mad_legacy_f32" { Op::LegacyMul } else { Op::FMul };
                let m = self.add(op, F32, &[a, b]);
                R::F(self.add(Op::FAdd, F32, &[m, c]))
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32" | "v_exp_f32"
            | "v_trunc_f32" | "v_floor_f32" | "v_ceil_f32" | "v_rndne_f32" => {
                let a = f(self, 0);
                let op = match name {
                    "v_rcp_f32" | "v_rcp_iflag_f32" => Op::Rcp,
                    "v_rsq_f32" => Op::Rsq,
                    "v_sqrt_f32" => Op::Sqrt,
                    "v_log_f32" => Op::Log2,
                    "v_exp_f32" => Op::Exp2,
                    "v_trunc_f32" => Op::Trunc,
                    "v_floor_f32" => Op::Floor,
                    "v_ceil_f32" => Op::Ceil,
                    _ => Op::RoundEven,
                };
                R::F(self.add(op, F32, &[a]))
            }
            "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3" => {
                let mut a = s(self, 0);
                if let Some(n) = name.strip_prefix("v_cvt_f32_ubyte") {
                    let (sh, ff) = (self.i(8 * u32::from(n.as_bytes()[0] - b'0')), self.i(0xFF));
                    a = self.add(Op::LShrPlain, I32, &[a, sh]);
                    a = self.add(Op::And, I32, &[a, ff]);
                }
                let op = if name == "v_cvt_f32_i32" { Op::SToF } else { Op::UToF };
                R::F(self.add(op, F32, &[a]))
            }
            "v_cvt_u32_f32" | "v_cvt_i32_f32" => {
                let a = f(self, 0);
                let op = if name == "v_cvt_u32_f32" { Op::FToU } else { Op::FToS };
                R::I(self.add(op, I32, &[a]))
            }
            "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32"
            | "v_mul_lo_u32" | "v_xnor_b32" | "v_min_u32" | "v_max_u32" | "v_min_i32" | "v_max_i32"
            | "v_mul_hi_u32" | "v_mul_hi_i32" | "v_mul_u32_u24" | "v_mul_i32_i24" => {
                let (a, b) = (s(self, 0), s(self, 1));
                let (op, a, b) = match name {
                    "v_and_b32" => (Op::And, a, b),
                    "v_or_b32" => (Op::Or, a, b),
                    "v_xor_b32" | "v_xnor_b32" => (Op::Xor, a, b),
                    "v_add_nc_u32" => (Op::Add, a, b),
                    "v_sub_nc_u32" => (Op::Sub, a, b),
                    "v_subrev_nc_u32" => (Op::Sub, b, a),
                    "v_min_u32" => (Op::UMin, a, b),
                    "v_max_u32" => (Op::UMax, a, b),
                    "v_min_i32" => (Op::SMin, a, b),
                    "v_max_i32" => (Op::SMax, a, b),
                    "v_mul_hi_u32" => (Op::MulHi { signed: false }, a, b),
                    "v_mul_hi_i32" => (Op::MulHi { signed: true }, a, b),
                    "v_mul_u32_u24" => (Op::Mul24 { signed: false }, a, b),
                    "v_mul_i32_i24" => (Op::Mul24 { signed: true }, a, b),
                    _ => (Op::Mul, a, b),
                };
                let mut r = self.add(op, I32, &[a, b]);
                if name == "v_xnor_b32" {
                    r = self.add(Op::Not, I32, &[r]);
                }
                R::I(r)
            }
            "v_not_b32" | "v_bfrev_b32" => {
                let a = s(self, 0);
                R::I(self.add(if name == "v_not_b32" { Op::Not } else { Op::BitRev }, I32, &[a]))
            }
            "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" => {
                let (sh, a) = (s(self, 0), s(self, 1));
                let op = match name {
                    "v_lshlrev_b32" => Op::Shl,
                    "v_lshrrev_b32" => Op::LShr,
                    _ => Op::AShr,
                };
                R::I(self.add(op, I32, &[a, sh]))
            }
            "v_lshl_add_u32" | "v_lshl_or_b32" | "v_add_lshl_u32" | "v_and_or_b32" | "v_or3_b32" | "v_xad_u32"
            | "v_add3_u32" | "v_xor3_b32" | "v_mad_u32_u24" | "v_mad_i32_i24" => {
                let (a, b, d) = (s(self, 0), s(self, 1), s(self, 2));
                let (o1, o2) = match name {
                    "v_lshl_add_u32" => (Op::Shl, Op::Add),
                    "v_lshl_or_b32" => (Op::Shl, Op::Or),
                    "v_and_or_b32" => (Op::And, Op::Or),
                    "v_or3_b32" => (Op::Or, Op::Or),
                    "v_xad_u32" => (Op::Xor, Op::Add),
                    "v_add3_u32" => (Op::Add, Op::Add),
                    "v_xor3_b32" => (Op::Xor, Op::Xor),
                    "v_mad_u32_u24" => (Op::Mul24 { signed: false }, Op::Add),
                    "v_mad_i32_i24" => (Op::Mul24 { signed: true }, Op::Add),
                    _ => (Op::Add, Op::Shl),
                };
                let t = self.add(o1, I32, &[a, b]);
                R::I(self.add(o2, I32, &[t, d]))
            }
            "v_bfe_u32" | "v_bfe_i32" => {
                let (a, off, w) = (s(self, 0), s(self, 1), s(self, 2));
                let k31 = self.i(31);
                let (off, w) = (self.add(Op::And, I32, &[off, k31]), self.add(Op::And, I32, &[w, k31]));
                R::I(self.add(Op::Bfe { signed: name == "v_bfe_i32" }, I32, &[a, off, w]))
            }
            "v_bfi_b32" => {
                let (m, a, b) = (s(self, 0), s(self, 1), s(self, 2));
                let nm = self.add(Op::Not, I32, &[m]);
                let (x, y) = (self.add(Op::And, I32, &[m, a]), self.add(Op::And, I32, &[nm, b]));
                R::I(self.add(Op::Or, I32, &[x, y]))
            }
            "v_cndmask_b32" => {
                let (Some(a), Some(b), Some(Operand::Scalar { code, .. })) = (v.src.first(), v.src.get(1), v.src.get(2))
                else {
                    return false;
                };
                let Some(m) = inst.read(Reg::S(*code)).and_then(|m| self.st.masks.get(&m).copied()) else {
                    return false;
                };
                let m = self.boolean(m, self.cur);
                let (a, b) = (self.operand(inst, a), self.operand(inst, b));
                if self.f.ty(a) == F32 && self.f.ty(b) == F32 {
                    R::F(self.add(Op::Select, F32, &[m, b, a]))
                } else {
                    let (a, b) = (self.as_i(a), self.as_i(b));
                    R::I(self.add(Op::Select, I32, &[m, b, a]))
                }
            }
            _ => return false,
        };
        match r {
            R::F(mut x) => {
                if v.omod != 0 {
                    let k = self.fk([1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)]);
                    x = self.add(Op::FMul, F32, &[x, k]);
                }
                if v.clamp {
                    x = self.add(Op::Saturate, F32, &[x]);
                }
                self.write_v(inst, dst, x, guard);
            }
            R::I(x) => {
                if v.clamp || v.omod != 0 {
                    return false;
                }
                self.write_v(inst, dst, x, guard);
            }
        }
        true
    }

    fn compare(&mut self, inst: &Inst, v: &Valu, rest: &str) -> bool {
        let Some((op, ty)) = rest.rsplit_once('_') else { return false };
        let r = match ty {
            "f32" => {
                let (a, b) = (self.fsrc(inst, v, 0), self.fsrc(inst, v, 1));
                let p = |lt, eq, gt, unordered| FPred { lt, eq, gt, unordered };
                let p = match op {
                    "lt" => p(true, false, false, false),
                    "eq" => p(false, true, false, false),
                    "le" => p(true, true, false, false),
                    "gt" => p(false, false, true, false),
                    "lg" => p(true, false, true, false),
                    "ge" => p(false, true, true, false),
                    "o" => p(true, true, true, false),
                    "u" => p(false, false, false, true),
                    "nge" => p(true, false, false, true),
                    "nlg" => p(false, true, false, true),
                    "ngt" => p(true, true, false, true),
                    "nle" => p(false, false, true, true),
                    "neq" => p(true, false, true, true),
                    "nlt" => p(false, true, true, true),
                    _ => return false,
                };
                self.add(Op::FCmp(p), BOOL, &[a, b])
            }
            "u32" | "i32" => {
                let Some(p) = ipred(rest) else { return false };
                let (a, b) = (self.isrc(inst, v, 0), self.isrc(inst, v, 1));
                self.add(Op::ICmp(p), BOOL, &[a, b])
            }
            _ => return false,
        };
        let code = if inst.name().starts_with("v_cmpx") {
            Some(victory_shader::ir::EXEC)
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            }
        };
        if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
            self.bits.insert(lo, r);
        }
        true
    }

    /// The view-heap index of the descriptor an access at `site` uses, if it is one loaded
    /// from a table of the heap.
    fn heap_index(&mut self, site: Site) -> Option<Val> {
        let d = self.res.descriptors.iter().find(|d| d.site == site && d.role == Role::Resource)?;
        let Source::Loaded { load, first } = d.source else { return None };
        if self.res.waterfall.loads.contains(&load) {
            return None;
        }
        let a = self.res.scalar.iter().find(|s| s.0 == load)?.1;
        match self.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap) => {}
            _ => return None,
        }
        let li = &self.p.blocks[load.0].insts[load.1];
        let Fields::Smem { base: Operand::Scalar { code, .. }, offset, soffset, .. } = &li.fields else {
            return None;
        };
        let base = li.read(Reg::S(*code))?;
        let mut addr = self.get(base);
        addr = self.as_i(addr);
        let k = self.i((*offset as u32).wrapping_add(4 * u32::from(first)));
        addr = self.add(Op::Add, I32, &[addr, k]);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset);
            let so = self.as_i(so);
            addr = self.add(Op::Add, I32, &[addr, so]);
        }
        let five = self.i(5);
        Some(self.add(Op::LShrPlain, I32, &[addr, five]))
    }

    /// Dword loads and stores of raw views of the heap, by byte offset.
    fn buffer(&mut self, inst: &Inst, site: Site) -> Result<bool, ShaderError> {
        let Fields::Buffer { data, addr, soffset, offset, offen, idxen, format, lds, tfe, .. } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
            return Ok(true);
        }
        let store = name.starts_with("buffer_store_");
        let refuse = |l: &mut Self, why| if store || name.contains("atomic") { l.refuse(inst, why) } else { Ok(false) };
        let count = match name {
            "buffer_load_dword" | "buffer_store_dword" => 1u8,
            "buffer_load_dwordx2" | "buffer_store_dwordx2" => 2,
            "buffer_load_dwordx3" | "buffer_store_dwordx3" => 3,
            "buffer_load_dwordx4" | "buffer_store_dwordx4" => 4,
            _ => return refuse(self, "a buffer access of a kind the prototype does not lift"),
        };
        if *lds || *tfe || format.is_some() || *idxen {
            return refuse(self, "an indexed or typed buffer access (prototype)");
        }
        // (a view the host keeps a stride for is read another way)
        if self.native.used.iter().any(|u| u.stride > 1) {
            return refuse(self, "a program with structured views (prototype)");
        }
        let (Operand::Vector { reg: areg, .. }, Some(Operand::Vector { reg: dreg, .. })) = (*addr, *data) else {
            return refuse(self, "a buffer operand");
        };
        let Some(index) = self.heap_index(site) else {
            return refuse(self, "a buffer whose descriptor is not a table entry (prototype)");
        };
        let mut off = self.i(u32::from(*offset));
        if *offen {
            let o = match inst.read(Reg::V(areg)) {
                Some(o) => self.get(o),
                None => self.poison("a buffer address"),
            };
            let o = self.as_i(o);
            off = self.add(Op::Add, I32, &[off, o]);
        }
        if !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
            let so = self.operand(inst, soffset);
            let so = self.as_i(so);
            off = self.add(Op::Add, I32, &[off, so]);
        }
        let guard = self.st.guards[site.0][site.1].map(|g| self.boolean(g, self.cur));
        let h = self.add(Op::Buffer { writable: store }, Ty::Handle, &[index]);
        for k in 0..count {
            let four = self.i(4 * u32::from(k));
            let at = if k == 0 { off } else { self.add(Op::Add, I32, &[off, four]) };
            if store {
                let x = match inst.read(Reg::V(dreg + k)) {
                    Some(x) => self.get(x),
                    None => self.poison("stored data"),
                };
                let x = self.as_i(x);
                let g = guard.unwrap_or_else(|| self.k(BOOL, 1));
                self.add(Op::RawStore(Addressing::Offset), Ty::Void, &[h, at, x, g]);
            } else {
                let x = self.add(Op::RawLoad(Addressing::Offset), I32, &[h, at]);
                self.write_v(inst, dreg + k, x, guard);
            }
        }
        Ok(true)
    }
}

/// Whether an instruction without a rule may read another lane's registers or works on the
/// wave as a whole (every scalar instruction does): its operands then count in every lane.
/// A vector, buffer, image or memory instruction that is none of the cross-lane ones reads
/// only its own lane's.
fn crosses_lanes(inst: &Inst) -> bool {
    let n = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || n.starts_with("v_permlane")
                || n.starts_with("v_read")
                || n.starts_with("v_write")
                || n.starts_with("v_mbcnt")
                || n.starts_with("v_movrel")
                || n.starts_with("v_swaprel")
                // (a result in a scalar register: a mask or a carry, read by the wave)
                || !matches!(v.dst, Some(Operand::Vector { .. }))
        }
        Fields::Buffer { .. } | Fields::Flat { .. } | Fields::Image { .. } => n.contains("bvh"),
        Fields::Ds { gds, .. } => *gds || n.contains("permute") || n.contains("swizzle"),
        _ => true,
    }
}

fn ipred(rest: &str) -> Option<IPred> {
    let (op, ty) = rest.rsplit_once('_')?;
    let signed = ty == "i32";
    Some(match op {
        "eq" => IPred::Eq,
        "ne" | "lg" => IPred::Ne,
        "lt" if signed => IPred::Slt,
        "le" if signed => IPred::Sle,
        "gt" if signed => IPred::Sgt,
        "ge" if signed => IPred::Sge,
        "lt" => IPred::Ult,
        "le" => IPred::Ule,
        "gt" => IPred::Ugt,
        "ge" => IPred::Uge,
        _ => return None,
    })
}
