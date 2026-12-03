//! The DXIL backend: the semantic IR to a container the present runtime binds like the old
//! translator's (same user-data buffer, same heap handles), so both outputs of one program
//! run side by side.
//!
//! An operation without a plain equal is expanded HERE, last, and only if no rule replaced
//! it: the expansions are the old translator's own (its default host profile), so an
//! unproven node costs what it costs today.

use std::collections::HashMap;

use victory_shader::emit::door::{Attr, Bin, Cast, Shader, Term as T, V, flags, pred};
use victory_shader::emit::{HostShader, loop_limit};
use victory_shader::{HwStage, ShaderError};

use crate::analysis::{Facts, Rate};
use crate::sir::{Addressing, BOOL, F32, FPred, Func, I32, IPred, Input, Op, Term, Val};

struct Gen<'a> {
    f: &'a Func,
    facts: &'a Facts,
    s: Shader,
    vals: HashMap<Val, V>,
    user_data: Option<V>,
    /// Our block of each IR block's start and end.
    head: Vec<usize>,
    tail: Vec<usize>,
    cur: usize,
    abort: Option<usize>,
}

/// Emits `f` (optimised or not) as a compute shader.
pub fn emit(f: &Func, facts: &Facts) -> Result<HostShader, ShaderError> {
    let mut s = Shader::new(false);
    s.threads = Some(f.threads);
    let mut g = Gen { f, facts, s, vals: HashMap::new(), user_data: None, head: Vec::new(), tail: Vec::new(), cur: 0, abort: None };
    for n in 0..f.blocks.len() {
        let b = if n == 0 { g.s.entry } else { g.s.m.new_block() };
        g.head.push(b);
        g.tail.push(b);
    }
    // Loop headers count their turns, as the old translator's do.
    let mut counters: HashMap<usize, V> = HashMap::new();
    for (n, b) in f.blocks.iter().enumerate() {
        if b.preds.iter().any(|&p| p >= n) {
            let phi = g.s.m.phi(g.head[n], g.s.t.i32);
            counters.insert(n, phi);
        }
    }
    let mut phis = Vec::new();
    let mut turns: HashMap<(usize, usize), V> = HashMap::new();
    for (n, b) in f.blocks.iter().enumerate() {
        g.cur = g.head[n];
        for &v in &b.insts {
            let i = f.inst(v);
            if i.op == Op::Phi {
                let ty = g.ty(v)?;
                let phi = g.s.m.phi(g.cur, ty);
                g.vals.insert(v, phi);
                phis.push((v, n));
                continue;
            }
            g.inst(v)?;
        }
        g.tail[n] = g.cur;
        let back = |t: usize| t <= n && counters.contains_key(&t);
        let limit = loop_limit();
        let turn = |g: &mut Gen, t: usize, p: u8| {
            let (one, k) = (g.s.m.i32(1), g.s.m.i32(limit));
            let next = g.s.m.bin(g.cur, Bin::Add, counters[&t], one);
            (next, g.s.m.cmp(g.cur, p, next, k))
        };
        let term = match b.term {
            Term::Return => T::Ret,
            Term::Jump(t) if back(t) => {
                let (next, ok) = turn(&mut g, t, pred::IULT);
                turns.insert((t, n), next);
                let abort = g.abort_block();
                T::CondBr(ok, g.head[t], abort)
            }
            Term::Jump(t) => T::Br(g.head[t]),
            Term::Branch { cond, taken, not_taken } => {
                let mut c = g.get(cond)?;
                if back(taken) {
                    let (next, ok) = turn(&mut g, taken, pred::IULT);
                    turns.insert((taken, n), next);
                    c = g.s.m.bin(g.cur, Bin::And, c, ok);
                } else if back(not_taken) {
                    let (next, stop) = turn(&mut g, not_taken, pred::IUGE);
                    turns.insert((not_taken, n), next);
                    c = g.s.m.bin(g.cur, Bin::Or, c, stop);
                }
                T::CondBr(c, g.head[taken], g.head[not_taken])
            }
        };
        g.s.m.terminate(g.cur, term);
    }
    // Joins, once every value exists.
    for (&t, &phi) in &counters {
        let zero = g.s.m.i32(0);
        let incoming = f.blocks[t].preds.iter().map(|&p| (turns.get(&(t, p)).copied().unwrap_or(zero), g.tail[p])).collect();
        g.s.m.set_phi(phi, incoming);
    }
    for (v, n) in phis {
        let mut incoming = Vec::new();
        for (k, &p) in f.blocks[n].preds.iter().enumerate() {
            let a = g.get(f.inst(v).args[k])?;
            incoming.push((a, g.tail[p]));
        }
        g.s.m.set_phi(g.vals[&v], incoming);
    }
    let user_data = f.user_data.clone();
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: g.s.finish(),
        user_data,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        raw_constants: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        group: Default::default(),
        wave_pairs: false,
        wave_form: "victory-xlat: one lane".into(),
    })
}

fn bad(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}

impl Gen<'_> {
    fn abort_block(&mut self) -> usize {
        if let Some(b) = self.abort {
            return b;
        }
        let b = self.s.m.new_block();
        self.s.m.terminate(b, T::Ret);
        self.abort = Some(b);
        b
    }

    fn ty(&mut self, v: Val) -> Result<victory_shader::emit::door::Ty, ShaderError> {
        Ok(match self.f.ty(v) {
            t if t == BOOL => self.s.t.i1,
            t if t == I32 => self.s.t.i32,
            t if t == F32 => self.s.t.f32,
            _ => return Err(bad("a value type the DXIL backend does not emit")),
        })
    }

    fn get(&mut self, v: Val) -> Result<V, ShaderError> {
        if let Some(&x) = self.vals.get(&v) {
            return Ok(x);
        }
        let i = self.f.inst(v);
        let entry = self.s.entry;
        let x = match i.op {
            Op::Const(k) if i.ty == BOOL => self.s.m.bool(k != 0),
            Op::Const(k) if i.ty == F32 => self.s.m.f32(k as u32),
            Op::Const(k) => self.s.m.i32(k as u32),
            Op::Undef if i.ty == BOOL => self.s.m.bool(false),
            Op::Undef => self.s.m.i32(0),
            Op::Input(Input::UserData(index)) => {
                self.s.user_data = self.s.user_data.max(index + 1);
                let h = match self.user_data {
                    Some(h) => h,
                    None => {
                        let h = self.s.user_data_handle();
                        self.user_data = Some(h);
                        h
                    }
                };
                let row = self.s.m.i32(index / 4);
                let r = self.s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, self.s.t.cbuf_ret, 59, &[h, row]);
                self.s.m.extract(entry, r, index % 4)
            }
            Op::Input(Input::ThreadId(c)) => {
                let k = self.s.m.i32(u32::from(c));
                self.s.op(entry, "threadIdInGroup.i32", Attr::ReadNone, self.s.t.i32, 95, &[k])
            }
            Op::Input(Input::GroupId(c)) => {
                let k = self.s.m.i32(u32::from(c));
                self.s.op(entry, "groupId.i32", Attr::ReadNone, self.s.t.i32, 94, &[k])
            }
            Op::Poison(what) | Op::Unknown { what, .. } => return Err(bad(what)),
            _ => return Err(bad("a value used before it is made")),
        };
        self.vals.insert(v, x);
        Ok(x)
    }

    fn unary(&mut self, op: u32, x: V) -> V {
        self.s.op(self.cur, "unary.f32", Attr::ReadNone, self.s.t.f32, op, &[x])
    }

    fn inst(&mut self, v: Val) -> Result<(), ShaderError> {
        let i = self.f.inst(v);
        let mut a = Vec::with_capacity(i.args.len());
        for &x in &i.args {
            a.push(self.get(x)?);
        }
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let m31 = |g: &mut Self, x: V| {
            let k = g.s.m.i32(31);
            g.s.m.bin(c, Bin::And, x, k)
        };
        let r = match &i.op {
            Op::Phi | Op::Const(_) | Op::Undef | Op::Input(_) | Op::Poison(_) => unreachable!("leaves and phis"),
            Op::Add | Op::FAdd => self.s.m.bin(c, Bin::Add, a[0], a[1]),
            Op::Sub | Op::FSub => self.s.m.bin(c, Bin::Sub, a[0], a[1]),
            Op::Mul | Op::FMul => self.s.m.bin(c, Bin::Mul, a[0], a[1]),
            Op::And => self.s.m.bin(c, Bin::And, a[0], a[1]),
            Op::Or => self.s.m.bin(c, Bin::Or, a[0], a[1]),
            Op::Xor => self.s.m.bin(c, Bin::Xor, a[0], a[1]),
            Op::Not => {
                let ones = if i.ty == BOOL { self.s.m.bool(true) } else { self.s.m.i32(u32::MAX) };
                self.s.m.bin(c, Bin::Xor, a[0], ones)
            }
            Op::Shl | Op::LShr | Op::AShr | Op::ShlPlain | Op::LShrPlain | Op::AShrPlain => {
                let count = if matches!(i.op, Op::Shl | Op::LShr | Op::AShr) { m31(self, a[1]) } else { a[1] };
                let op = match i.op {
                    Op::Shl | Op::ShlPlain => Bin::Shl,
                    Op::LShr | Op::LShrPlain => Bin::LShr,
                    _ => Bin::AShr,
                };
                self.s.m.bin(c, op, a[0], count)
            }
            Op::MulHi { signed } => {
                let i64t = self.s.m.int(64);
                let ext = if *signed { Cast::SExt } else { Cast::ZExt };
                let (x, y) = (self.s.m.cast(c, ext, a[0], i64t), self.s.m.cast(c, ext, a[1], i64t));
                let p = self.s.m.bin(c, Bin::Mul, x, y);
                let k32 = self.s.m.int_const(i64t, 32);
                let hi = self.s.m.bin(c, Bin::LShr, p, k32);
                self.s.flags |= flags::INT64;
                self.s.m.cast(c, Cast::Trunc, hi, i32t)
            }
            Op::Mul24 { signed } => {
                let (k8, back) = (self.s.m.i32(8), if *signed { Bin::AShr } else { Bin::LShr });
                let x = self.s.m.bin(c, Bin::Shl, a[0], k8);
                let x = self.s.m.bin(c, back, x, k8);
                let y = self.s.m.bin(c, Bin::Shl, a[1], k8);
                let y = self.s.m.bin(c, back, y, k8);
                self.s.m.bin(c, Bin::Mul, x, y)
            }
            Op::UMin | Op::UMax | Op::SMin | Op::SMax => {
                let p = match i.op {
                    Op::UMin => pred::IULT,
                    Op::UMax => pred::IUGT,
                    Op::SMin => pred::SLT,
                    _ => pred::SGT,
                };
                let first = self.s.m.cmp(c, p, a[0], a[1]);
                self.s.m.select(c, first, a[0], a[1])
            }
            Op::Bfe { signed } => {
                let (k31, k32, zero, one, ones) =
                    (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(u32::MAX));
                let off = self.s.m.bin(c, Bin::And, a[1], k31);
                let shifted = self.s.m.bin(c, if *signed { Bin::AShr } else { Bin::LShr }, a[0], off);
                let full = self.s.m.cmp(c, pred::IUGE, a[2], k32);
                let w = self.s.m.bin(c, Bin::And, a[2], k31);
                let mask = self.s.m.bin(c, Bin::Shl, one, w);
                let mask = self.s.m.bin(c, Bin::Sub, mask, one);
                let mask = self.s.m.select(c, full, ones, mask);
                let r = self.s.m.bin(c, Bin::And, shifted, mask);
                if *signed {
                    let left = self.s.m.bin(c, Bin::Sub, k32, w);
                    let left = self.s.m.bin(c, Bin::And, left, k31);
                    let t = self.s.m.bin(c, Bin::Shl, r, left);
                    let t = self.s.m.bin(c, Bin::AShr, t, left);
                    let is0 = self.s.m.cmp(c, pred::EQ, w, zero);
                    let keep = self.s.m.bin(c, Bin::Or, full, is0);
                    self.s.m.select(c, keep, r, t)
                } else {
                    r
                }
            }
            Op::BitRev => self.s.op(c, "unary.i32", Attr::ReadNone, i32t, 30, &[a[0]]),
            Op::CountBits => self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[a[0]]),
            Op::FindLsb => self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[a[0]]),
            Op::LegacyMul => {
                let p = self.s.m.bin(c, Bin::Mul, a[0], a[1]);
                let zero = self.s.m.f32(0);
                let (az, bz) = (self.s.m.cmp(c, pred::OEQ, a[0], zero), self.s.m.cmp(c, pred::OEQ, a[1], zero));
                let z = self.s.m.bin(c, Bin::Or, az, bz);
                self.s.m.select(c, z, zero, p)
            }
            Op::Fma => self.s.op(c, "tertiary.f32", Attr::ReadNone, f32t, 46, &[a[0], a[1], a[2]]),
            Op::FMin | Op::FMax | Op::FMinPlain | Op::FMaxPlain => {
                let max = matches!(i.op, Op::FMax | Op::FMaxPlain);
                let r = self.s.op(c, "binary.f32", Attr::ReadNone, f32t, if max { 35 } else { 36 }, &[a[0], a[1]]);
                if matches!(i.op, Op::FMinPlain | Op::FMaxPlain) {
                    r
                } else {
                    // Of two zeros: the positive one for max, the negative one for min.
                    let (ia, ib) = (self.s.m.cast(c, Cast::Bitcast, a[0], i32t), self.s.m.cast(c, Cast::Bitcast, a[1], i32t));
                    let either = self.s.m.bin(c, Bin::Or, ia, ib);
                    let magnitude = self.s.m.i32(0x7FFF_FFFF);
                    let either = self.s.m.bin(c, Bin::And, either, magnitude);
                    let zero = self.s.m.i32(0);
                    let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
                    let sign = self.s.m.bin(c, if max { Bin::And } else { Bin::Or }, ia, ib);
                    let signed = self.s.m.cast(c, Cast::Bitcast, sign, f32t);
                    self.s.m.select(c, zeros, signed, r)
                }
            }
            Op::FNeg => {
                let z = self.s.m.f32(0x8000_0000);
                self.s.m.bin(c, Bin::Sub, z, a[0])
            }
            Op::FAbs => self.unary(6, a[0]),
            Op::Saturate => self.unary(7, a[0]),
            Op::Rcp => {
                let one = self.s.m.f32(1.0f32.to_bits());
                self.s.m.bin(c, Bin::SDiv, one, a[0])
            }
            Op::Rsq => self.unary(25, a[0]),
            Op::Sqrt => self.unary(24, a[0]),
            Op::Floor => self.unary(27, a[0]),
            Op::Ceil => self.unary(28, a[0]),
            Op::Trunc => self.unary(29, a[0]),
            Op::RoundEven => self.unary(26, a[0]),
            Op::Exp2 => self.unary(21, a[0]),
            Op::Log2 => self.unary(23, a[0]),
            Op::UToF => self.s.m.cast(c, Cast::UiToFp, a[0], f32t),
            Op::SToF => self.s.m.cast(c, Cast::SiToFp, a[0], f32t),
            Op::FToU => self.s.m.cast(c, Cast::FpToUi, a[0], i32t),
            Op::FToS => self.s.m.cast(c, Cast::FpToSi, a[0], i32t),
            Op::Bits => self.s.m.cast(c, Cast::Bitcast, a[0], i32t),
            Op::Float => self.s.m.cast(c, Cast::Bitcast, a[0], f32t),
            Op::ZExt => self.s.m.cast(c, Cast::ZExt, a[0], i32t),
            Op::ICmp(p) => {
                let p = match p {
                    IPred::Eq => pred::EQ,
                    IPred::Ne => pred::NE,
                    IPred::Ult => pred::IULT,
                    IPred::Ule => pred::IULE,
                    IPred::Ugt => pred::IUGT,
                    IPred::Uge => pred::IUGE,
                    IPred::Slt => pred::SLT,
                    IPred::Sle => pred::SLE,
                    IPred::Sgt => pred::SGT,
                    IPred::Sge => pred::SGE,
                };
                self.s.m.cmp(c, p, a[0], a[1])
            }
            Op::FCmp(p) => {
                if *p == (FPred { lt: true, eq: false, gt: true, unordered: false }) {
                    // (one driver reads the ordered "not equal" as the unordered one)
                    let (lt, gt) = (self.s.m.cmp(c, pred::OLT, a[0], a[1]), self.s.m.cmp(c, pred::OGT, a[0], a[1]));
                    self.s.m.bin(c, Bin::Or, lt, gt)
                } else {
                    let code = match (p.lt, p.eq, p.gt, p.unordered) {
                        (false, true, false, false) => pred::OEQ,
                        (false, false, true, false) => pred::OGT,
                        (false, true, true, false) => pred::OGE,
                        (true, false, false, false) => pred::OLT,
                        (true, true, false, false) => pred::OLE,
                        (true, true, true, false) => pred::ORD,
                        (false, false, false, true) => pred::UNO,
                        (false, true, false, true) => pred::UEQ,
                        (false, false, true, true) => pred::UGT,
                        (false, true, true, true) => pred::UGE,
                        (true, false, false, true) => pred::ULT,
                        (true, true, false, true) => pred::ULE,
                        (true, false, true, true) => pred::UNE,
                        _ => return Err(bad("a float compare")),
                    };
                    self.s.m.cmp(c, code, a[0], a[1])
                }
            }
            Op::Select => self.s.m.select(c, a[0], a[1], a[2]),
            Op::Wave(_) => return Err(bad("a wave operation (DXIL backend of the prototype)")),
            Op::Unknown { what, .. } => return Err(bad(what)),
            Op::Buffer { writable } => {
                let per_lane = self.facts.rate(i.args[0]) == Rate::Lane;
                self.s.heap_handle(c, a[0], false, per_lane, (11 | if *writable { 0x1000 } else { 0 }, 0))
            }
            Op::RawLoad(Addressing::Offset) => {
                let (iu, mask, align) = (self.s.m.undef(i32t), self.s.m.i8(1), self.s.m.i32(4));
                let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[a[0], a[1], iu, mask, align]);
                let x = self.s.m.extract(c, r, 0);
                self.s.m.cast(c, Cast::Bitcast, x, i32t)
            }
            Op::RawStore(Addressing::Offset) => {
                let guarded = self.f.const_of(i.args[3]) != Some(1);
                let after = if guarded {
                    let (body, after) = (self.s.m.new_block(), self.s.m.new_block());
                    self.s.m.terminate(self.cur, T::CondBr(a[3], body, after));
                    self.cur = body;
                    Some(after)
                } else {
                    None
                };
                let c = self.cur;
                let (iu, mask, align) = (self.s.m.undef(i32t), self.s.m.i8(1), self.s.m.i32(4));
                let void = self.s.t.void;
                let r = self.s.op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[a[0], a[1], iu, a[2], iu, iu, iu, mask, align]);
                if let Some(after) = after {
                    self.s.m.terminate(self.cur, T::Br(after));
                    self.cur = after;
                }
                r
            }
            Op::RawLoad(Addressing::Indexed) | Op::RawStore(Addressing::Indexed) => {
                return Err(bad("an indexed access (DXIL backend of the prototype)"));
            }
        };
        self.vals.insert(v, r);
        Ok(())
    }
}
