//! Analyses over the semantic IR, run to a fixed point over the whole function (through
//! joins and around loops) BEFORE any target code exists:
//!
//! * [`Rate`]: whether a value is a constant, the same in every lane of a wave, or the
//!   lane's own;
//! * [`IRange`]: the unsigned range of an integer;
//! * [`FRange`]: the range of a float, whether it may be no number, and which zeros it may
//!   be.
//!
//! The rules ([`crate::rules`]) drop an emulation only where these facts prove the plain
//! form equal. Every transfer function over-approximates: an unknown operation gives the
//! full range.

use crate::sir::{BOOL, F32, Func, I32, Input, Op, Scalar, Term, Ty, Val};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Rate {
    Const,
    /// The same in every lane of a wave.
    Wave,
    Lane,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IRange {
    pub lo: u32,
    pub hi: u32,
}

impl IRange {
    pub const FULL: IRange = IRange { lo: 0, hi: u32::MAX };

    fn k(x: u32) -> Self {
        IRange { lo: x, hi: x }
    }

    fn join(self, o: Self) -> Self {
        IRange { lo: self.lo.min(o.lo), hi: self.hi.max(o.hi) }
    }
}

/// Every number from `lo` to `hi` (infinities when a bound is one), no number when `nan`,
/// and of the zeros only those flagged.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FRange {
    pub lo: f32,
    pub hi: f32,
    pub nan: bool,
    pub pos_zero: bool,
    pub neg_zero: bool,
}

impl FRange {
    pub const FULL: FRange =
        FRange { lo: f32::NEG_INFINITY, hi: f32::INFINITY, nan: true, pos_zero: true, neg_zero: true };

    fn k(x: f32) -> Self {
        if x.is_nan() {
            return FRange { lo: f32::INFINITY, hi: f32::NEG_INFINITY, nan: true, pos_zero: false, neg_zero: false };
        }
        FRange { lo: x, hi: x, nan: false, pos_zero: x == 0.0 && x.is_sign_positive(), neg_zero: x == 0.0 && x.is_sign_negative() }
    }

    /// No number at all (`lo > hi`): only a constant that is no number.
    fn empty(&self) -> bool {
        self.lo > self.hi
    }

    pub fn may_zero(&self) -> bool {
        self.pos_zero || self.neg_zero
    }

    pub fn may_inf(&self) -> bool {
        !self.empty() && (self.lo == f32::NEG_INFINITY || self.hi == f32::INFINITY)
    }

    /// Whether some value is not a zero (a number or not).
    pub fn may_nonzero(&self) -> bool {
        self.nan || (!self.empty() && (self.lo != 0.0 || self.hi != 0.0))
    }

    pub fn may_negative(&self) -> bool {
        self.neg_zero || (!self.empty() && self.lo < 0.0)
    }

    pub fn may_positive(&self) -> bool {
        self.pos_zero || (!self.empty() && self.hi > 0.0)
    }

    fn join(self, o: Self) -> Self {
        FRange {
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
            nan: self.nan || o.nan,
            pos_zero: self.pos_zero || o.pos_zero,
            neg_zero: self.neg_zero || o.neg_zero,
        }
    }

    /// From bounds computed in f64, rounded outward; `zero`: both zeros where 0 is inside.
    fn of(lo: f64, hi: f64, nan: bool) -> Self {
        let down = |x: f64| {
            if x.is_nan() {
                return f32::NEG_INFINITY;
            }
            let y = x as f32;
            if f64::from(y) > x { y.next_down() } else { y }
        };
        let up = |x: f64| {
            if x.is_nan() {
                return f32::INFINITY;
            }
            let y = x as f32;
            if f64::from(y) < x { y.next_up() } else { y }
        };
        let (mut lo, mut hi) = (down(lo), up(hi));
        // A result below the smallest float rounds to a zero.
        let tiny = f32::from_bits(1);
        if lo > 0.0 && lo <= tiny {
            lo = 0.0;
        }
        if hi < 0.0 && hi >= -tiny {
            hi = 0.0;
        }
        let zero = lo <= 0.0 && hi >= 0.0;
        FRange { lo, hi, nan, pos_zero: zero, neg_zero: zero }
    }
}

#[derive(Clone, Debug)]
pub struct Facts {
    pub rate: Vec<Rate>,
    pub int: Vec<IRange>,
    pub float: Vec<FRange>,
}

impl Facts {
    pub fn int(&self, v: Val) -> IRange {
        self.int[v.0 as usize]
    }

    pub fn float(&self, v: Val) -> FRange {
        self.float[v.0 as usize]
    }

    pub fn rate(&self, v: Val) -> Rate {
        self.rate[v.0 as usize]
    }
}

/// Rounds of the range iteration before a value that still grows is given the full range.
const WIDEN: usize = 6;

pub fn analyse(f: &Func) -> Facts {
    analyse_with(f, true)
}

/// [`analyse`] as an instruction-at-a-time translator could have it: nothing is known of a
/// value joined by control flow (a phi). For telling which proofs need the whole function.
pub fn analyse_local(f: &Func) -> Facts {
    analyse_with(f, false)
}

fn analyse_with(f: &Func, joins: bool) -> Facts {
    let n = f.insts.len();
    let mut int: Vec<Option<IRange>> = vec![None; n];
    let mut float: Vec<Option<FRange>> = vec![None; n];
    for (k, i) in f.insts.iter().enumerate() {
        if i.block == usize::MAX {
            let (a, b) = leaf(f, &i.op, i.ty);
            (int[k], float[k]) = (Some(a), Some(b));
        }
    }
    for round in 0.. {
        let mut changed = false;
        for b in &f.blocks {
            for &v in &b.insts {
                let i = f.inst(v);
                let (ni, nf) = if !joins && i.op == Op::Phi {
                    (Some(if i.ty == BOOL { IRange { lo: 0, hi: 1 } } else { IRange::FULL }), Some(FRange::FULL))
                } else {
                    (int_of(f, v, &int), float_of(f, v, &int, &float))
                };
                let k = v.0 as usize;
                if let Some(mut ni) = ni {
                    if let Some(old) = int[k] {
                        ni = ni.join(old);
                        if ni != old && round >= WIDEN {
                            ni = IRange::FULL;
                        }
                    }
                    if int[k] != Some(ni) {
                        int[k] = Some(ni);
                        changed = true;
                    }
                }
                if let Some(mut nf) = nf {
                    if let Some(old) = float[k] {
                        nf = nf.join(old);
                        if nf != old && round >= WIDEN {
                            nf = FRange { nan: nf.nan, ..FRange::FULL };
                            if nf != old && round >= 2 * WIDEN {
                                nf = FRange::FULL;
                            }
                        }
                    }
                    if float[k] != Some(nf) {
                        float[k] = Some(nf);
                        changed = true;
                    }
                }
                let _ = i;
            }
        }
        if !changed {
            break;
        }
    }
    Facts {
        rate: rates(f),
        int: int.into_iter().map(|r| r.unwrap_or(IRange::FULL)).collect(),
        float: float.into_iter().map(|r| r.unwrap_or(FRange::FULL)).collect(),
    }
}

fn leaf(f: &Func, op: &Op, ty: Ty) -> (IRange, FRange) {
    match *op {
        Op::Const(k) if ty == F32 => (IRange::k(k as u32), FRange::k(f32::from_bits(k as u32))),
        Op::Const(k) => (IRange::k(k as u32), FRange::k(f32::from_bits(k as u32))),
        Op::Input(Input::ThreadId(c)) => {
            (IRange { lo: 0, hi: f.threads[usize::from(c).min(2)].max(1) - 1 }, FRange::FULL)
        }
        _ => (IRange::FULL, FRange::FULL),
    }
}

fn bits_mask(x: u32) -> u32 {
    if x == 0 { 0 } else { u32::MAX >> x.leading_zeros() }
}

/// `None`: no argument has a range yet (the value is not reached).
fn int_of(f: &Func, v: Val, int: &[Option<IRange>]) -> Option<IRange> {
    let i = f.inst(v);
    if !matches!(i.ty, Ty::S(Scalar::Int(32)) | Ty::S(Scalar::Bool)) {
        return Some(IRange::FULL);
    }
    let arg = |k: usize| int[i.args[k].0 as usize];
    if i.op == Op::Phi {
        return i.args.iter().filter_map(|a| int[a.0 as usize]).reduce(IRange::join);
    }
    if i.ty == BOOL {
        return Some(IRange { lo: 0, hi: 1 });
    }
    let full = Some(IRange::FULL);
    let two = |k: usize, l: usize| Some((arg(k)?, arg(l)?));
    Some(match &i.op {
        Op::And => {
            let (a, b) = two(0, 1)?;
            IRange { lo: 0, hi: a.hi.min(b.hi) }
        }
        Op::Or | Op::Xor => {
            let (a, b) = two(0, 1)?;
            IRange { lo: 0, hi: bits_mask(a.hi.max(b.hi)) }
        }
        Op::Add => {
            let (a, b) = two(0, 1)?;
            match (a.lo.checked_add(b.lo), a.hi.checked_add(b.hi)) {
                (Some(lo), Some(hi)) => IRange { lo, hi },
                _ => return full,
            }
        }
        Op::Sub => {
            let (a, b) = two(0, 1)?;
            if a.lo >= b.hi { IRange { lo: a.lo - b.hi, hi: a.hi - b.lo } } else { return full }
        }
        Op::Mul | Op::Mul24 { signed: false } => {
            let (mut a, mut b) = two(0, 1)?;
            if matches!(i.op, Op::Mul24 { .. }) {
                if a.hi > 0xFF_FFFF {
                    a = IRange { lo: 0, hi: 0xFF_FFFF };
                }
                if b.hi > 0xFF_FFFF {
                    b = IRange { lo: 0, hi: 0xFF_FFFF };
                }
            }
            match a.hi.checked_mul(b.hi) {
                Some(hi) => IRange { lo: a.lo * b.lo, hi },
                None => return full,
            }
        }
        Op::MulHi { signed: false } => {
            let (a, b) = two(0, 1)?;
            IRange { lo: 0, hi: ((u64::from(a.hi) * u64::from(b.hi)) >> 32) as u32 }
        }
        Op::Shl | Op::ShlPlain => {
            let (a, c) = two(0, 1)?;
            if c.hi > 31 {
                return full;
            }
            match a.hi.checked_shl(c.hi).filter(|x| x >> c.hi == a.hi) {
                Some(hi) => IRange { lo: a.lo << c.lo, hi },
                None => return full,
            }
        }
        Op::LShr | Op::LShrPlain => {
            let (a, c) = two(0, 1)?;
            if c.hi > 31 { IRange { lo: 0, hi: a.hi } } else { IRange { lo: a.lo >> c.hi, hi: a.hi >> c.lo } }
        }
        Op::UMin => {
            let (a, b) = two(0, 1)?;
            IRange { lo: a.lo.min(b.lo), hi: a.hi.min(b.hi) }
        }
        Op::UMax => {
            let (a, b) = two(0, 1)?;
            IRange { lo: a.lo.max(b.lo), hi: a.hi.max(b.hi) }
        }
        Op::Bfe { signed: false } => {
            let (a, w) = two(0, 2)?;
            let cap = if w.hi >= 32 { u32::MAX } else { (1u32 << w.hi) - 1 };
            IRange { lo: 0, hi: a.hi.min(cap) }
        }
        Op::ZExt => IRange { lo: 0, hi: 1 },
        Op::CountBits => IRange { lo: 0, hi: 32 },
        Op::Select => arg(1).into_iter().chain(arg(2)).reduce(IRange::join)?,
        Op::Bits => return full,
        _ => return full,
    })
}

/// The float range of `v`; for a 32-bit integer, of its bits read as a float (a register
/// dword that carries a float through a join or a guarded write is typed as an integer).
fn float_of(f: &Func, v: Val, int: &[Option<IRange>], float: &[Option<FRange>]) -> Option<FRange> {
    let i = f.inst(v);
    let arg = |k: usize| float[i.args[k].0 as usize];
    if i.op == Op::Phi {
        return i.args.iter().filter_map(|a| float[a.0 as usize]).reduce(FRange::join);
    }
    if i.ty != F32 {
        return match i.op {
            // The same bits.
            Op::Bits => arg(0),
            Op::Select if i.ty == I32 => arg(1).into_iter().chain(arg(2)).reduce(FRange::join),
            _ => Some(FRange::FULL),
        };
    }
    let full = Some(FRange::FULL);
    let d = |x: f32| f64::from(x);
    let du = |x: u32| f64::from(x);
    Some(match &i.op {
        Op::UToF => {
            let a = int[i.args[0].0 as usize]?;
            let mut r = FRange::of(du(a.lo), du(a.hi), false);
            r.neg_zero = false;
            r
        }
        Op::SToF => {
            let a = int[i.args[0].0 as usize]?;
            let mut r = if a.hi <= i32::MAX as u32 { FRange::of(du(a.lo), du(a.hi), false) } else { FRange::of(-2147483648.0, 2147483648.0, false) };
            r.neg_zero = false;
            r
        }
        Op::FAbs => {
            let a = arg(0)?;
            if a.empty() {
                return Some(a);
            }
            let (x, y) = (a.lo.abs(), a.hi.abs());
            let lo = if a.lo <= 0.0 && a.hi >= 0.0 { 0.0 } else { x.min(y) };
            FRange { lo, hi: x.max(y), nan: a.nan, pos_zero: a.may_zero(), neg_zero: false }
        }
        Op::FNeg => {
            let a = arg(0)?;
            FRange { lo: -a.hi, hi: -a.lo, nan: a.nan, pos_zero: a.neg_zero, neg_zero: a.pos_zero }
        }
        Op::Saturate => {
            let a = arg(0)?;
            let (lo, hi) = if a.empty() { (0.0, 0.0) } else { (a.lo.clamp(0.0, 1.0), a.hi.clamp(0.0, 1.0)) };
            let lo = if a.nan { 0.0 } else { lo };
            FRange { lo, hi, nan: false, pos_zero: lo == 0.0, neg_zero: a.neg_zero }
        }
        Op::FAdd | Op::FSub => {
            let (a, mut b) = (arg(0)?, arg(1)?);
            if i.op == Op::FSub {
                b = FRange { lo: -b.hi, hi: -b.lo, nan: b.nan, pos_zero: b.neg_zero, neg_zero: b.pos_zero };
            }
            if a.empty() || b.empty() {
                return Some(FRange::k(f32::NAN));
            }
            let cancel = (a.hi == f32::INFINITY && b.lo == f32::NEG_INFINITY) || (a.lo == f32::NEG_INFINITY && b.hi == f32::INFINITY);
            let mut r = FRange::of(d(a.lo) + d(b.lo), d(a.hi) + d(b.hi), a.nan || b.nan || cancel);
            // A sum is the negative zero only of two negative zeros.
            r.neg_zero = a.neg_zero && b.neg_zero;
            r
        }
        Op::FMul | Op::LegacyMul => mul(arg(0)?, arg(1)?, i.op == Op::LegacyMul),
        Op::Fma => {
            let (m, c) = (mul(arg(0)?, arg(1)?, false), arg(2)?);
            if m.empty() || c.empty() {
                return Some(FRange::k(f32::NAN));
            }
            let cancel = (m.hi == f32::INFINITY && c.lo == f32::NEG_INFINITY) || (m.lo == f32::NEG_INFINITY && c.hi == f32::INFINITY);
            FRange::of(d(m.lo) + d(c.lo), d(m.hi) + d(c.hi), m.nan || c.nan || cancel)
        }
        Op::FMin | Op::FMax | Op::FMinPlain | Op::FMaxPlain => {
            let (a, b) = (arg(0)?, arg(1)?);
            let max = matches!(i.op, Op::FMax | Op::FMaxPlain);
            match (a.empty(), b.empty()) {
                (true, _) => return Some(b),
                (_, true) => return Some(a),
                _ => {}
            }
            // Of two numbers the smaller (larger); of a number and no number, the number.
            let (mut lo, mut hi) = if max { (a.lo.max(b.lo), a.hi.max(b.hi)) } else { (a.lo.min(b.lo), a.hi.min(b.hi)) };
            if a.nan {
                (lo, hi) = (lo.min(b.lo), hi.max(b.hi));
            }
            if b.nan {
                (lo, hi) = (lo.min(a.lo), hi.max(a.hi));
            }
            let inside = lo <= 0.0 && hi >= 0.0;
            FRange { lo, hi, nan: a.nan && b.nan, pos_zero: inside && (a.pos_zero || b.pos_zero), neg_zero: inside && (a.neg_zero || b.neg_zero) }
        }
        Op::Rcp => {
            let a = arg(0)?;
            if a.empty() || a.may_zero() || (a.lo < 0.0 && a.hi > 0.0) {
                return Some(FRange { nan: a.nan, ..FRange::FULL });
            }
            FRange::of(1.0 / d(a.hi), 1.0 / d(a.lo), a.nan)
        }
        Op::Sqrt => {
            let a = arg(0)?;
            if a.empty() {
                return Some(a);
            }
            let neg = a.lo < 0.0;
            let mut r = FRange::of(d(a.lo.max(0.0)).sqrt(), d(a.hi.max(0.0)).sqrt(), a.nan || neg);
            (r.pos_zero, r.neg_zero) = (a.pos_zero || neg, a.neg_zero);
            r
        }
        Op::Floor | Op::Ceil | Op::Trunc | Op::RoundEven => {
            let a = arg(0)?;
            if a.empty() {
                return Some(a);
            }
            FRange::of(d(a.lo).floor(), d(a.hi).ceil(), a.nan)
        }
        Op::Exp2 => {
            let a = arg(0)?;
            if a.empty() {
                return Some(a);
            }
            // (the host's exponential is an approximation: a margin on both sides)
            FRange::of(d(a.lo).exp2() * 0.99, d(a.hi).exp2() * 1.01, a.nan)
        }
        Op::Select => arg(1).into_iter().chain(arg(2)).reduce(FRange::join)?,
        // The same bits: what the integer is known to be as a float.
        Op::Float => {
            let a = int[i.args[0].0 as usize]?;
            if a.lo == a.hi { FRange::k(f32::from_bits(a.lo)) } else { arg(0)? }
        }
        _ => return full,
    })
}

fn mul(a: FRange, b: FRange, legacy: bool) -> FRange {
    if a.empty() || b.empty() {
        // (a legacy product with a zero is a zero even of no number)
        let other = if a.empty() { b } else { a };
        let mut r = FRange::k(f32::NAN);
        if legacy && other.may_zero() {
            (r.lo, r.hi, r.pos_zero) = (0.0, 0.0, true);
            r.nan = other.may_nonzero();
        }
        return r;
    }
    let d = |x: f32| f64::from(x);
    let p = |x: f32, y: f32| if x == 0.0 || y == 0.0 { 0.0 } else { d(x) * d(y) };
    let c = [p(a.lo, b.lo), p(a.lo, b.hi), p(a.hi, b.lo), p(a.hi, b.hi)];
    let (lo, hi) = (c.iter().copied().fold(f64::INFINITY, f64::min), c.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let zero_inf = (a.may_zero() && b.may_inf()) || (b.may_zero() && a.may_inf());
    let nan = if legacy {
        (a.nan && b.may_nonzero()) || (b.nan && a.may_nonzero())
    } else {
        a.nan || b.nan || zero_inf
    };
    let mut r = FRange::of(lo, hi, nan);
    if a.may_zero() || b.may_zero() {
        r.lo = r.lo.min(0.0);
        r.hi = r.hi.max(0.0);
        r.pos_zero = true;
        r.neg_zero = !legacy;
    }
    if legacy {
        // A legacy product with a zero factor is the positive zero; a negative zero is
        // only a product of two numbers that underflows.
        r.neg_zero = r.lo <= 0.0 && r.hi >= 0.0 && (a.may_negative() || b.may_negative());
    }
    r
}

/// Uniformity: a value is the lane's own if an argument is, or if it is joined where lanes
/// may have come different ways.
fn rates(f: &Func) -> Vec<Rate> {
    let n = f.insts.len();
    let mut rate = vec![Rate::Const; n];
    for (k, i) in f.insts.iter().enumerate() {
        rate[k] = match i.op {
            Op::Input(Input::ThreadId(_)) => Rate::Lane,
            Op::Unknown { .. } => Rate::Lane,
            Op::Input(_) | Op::Undef | Op::Poison(_) => Rate::Wave,
            _ => Rate::Const,
        };
    }
    let idom = f.idoms();
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if b == 0 || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    };
    loop {
        let mut changed = false;
        // Blocks closed by a branch that lanes may take differently.
        let split: Vec<bool> = f
            .blocks
            .iter()
            .map(|b| matches!(b.term, Term::Branch { cond, .. } if rate[cond.0 as usize] == Rate::Lane))
            .collect();
        for (bn, b) in f.blocks.iter().enumerate() {
            for &v in &b.insts {
                let i = f.inst(v);
                let mut r = i.args.iter().map(|a| rate[a.0 as usize]).max().unwrap_or(Rate::Const);
                match i.op {
                    Op::Wave(_) => r = Rate::Wave,
                    Op::Unknown { .. } => r = Rate::Lane,
                    Op::RawLoad(_) => r = r.max(Rate::Wave),
                    Op::Phi => {
                        r = r.max(Rate::Wave);
                        // Lanes differ at a join if a lane-varying branch lies between the
                        // join's dominator and the join (for a loop header: in its loop).
                        let d = idom[bn];
                        let between = (0..f.blocks.len()).any(|x| {
                            split[x] && x != bn && dominates(d, x) && (x >= d) && (x < bn || dominates(bn, x))
                        }) || (split[bn] && b.preds.iter().any(|&p| p >= bn));
                        if between {
                            r = Rate::Lane;
                        }
                    }
                    _ => {}
                }
                if r > rate[v.0 as usize] {
                    rate[v.0 as usize] = r;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let _ = I32;
    rate
}
