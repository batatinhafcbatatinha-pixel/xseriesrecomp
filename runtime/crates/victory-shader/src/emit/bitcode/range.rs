//! Forward f32 facts over completed SSA. No observation of runtime inputs is a proof.
//! Intervals include infinities but exclude NaNs; class flags preserve signed zeros.
use super::{Bin, Cast, Module, Op, TypeDef, V};
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};

pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RANGE.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RANGE").is_some_and(|v| v == "1"))
}
#[cfg(test)]
thread_local! {
    /// A test's setting of [`on`], for its thread only.
    pub(crate) static TEST_RANGE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
static PLAIN_CENSUS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CENSUS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
#[cfg(test)]
pub fn census() -> [u64; 5] {
    std::array::from_fn(|i| CENSUS[i].load(Relaxed))
}
#[cfg(test)]
pub fn plain_census() -> [u64; 3] {
    std::array::from_fn(|i| PLAIN_CENSUS[i].load(Relaxed))
}
const NAN: u8 = 1;
const PINF: u8 = 2;
const NINF: u8 = 4;
const PZERO: u8 = 8;
const NZERO: u8 = 16;
const SUB: u8 = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fact {
    classes: u8,
    interval: Option<(f64, f64)>,
}
impl Fact {
    const BOTTOM: Self = Self {
        classes: 0,
        interval: None,
    };
    const TOP: Self = Self {
        classes: 63,
        interval: Some((f64::NEG_INFINITY, f64::INFINITY)),
    };
    fn constant(x: f32) -> Self {
        if x.is_nan() {
            return Self {
                classes: NAN,
                interval: None,
            };
        }
        let classes = if x == f32::INFINITY {
            PINF
        } else if x == f32::NEG_INFINITY {
            NINF
        } else if x == 0.0 {
            if x.is_sign_negative() { NZERO } else { PZERO }
        } else if x.is_subnormal() {
            SUB
        } else {
            0
        };
        if x.is_subnormal() {
            return Self {
                classes: classes | if x.is_sign_negative() { NZERO } else { PZERO },
                interval: Some(((x as f64).min(0.0), (x as f64).max(0.0))),
            };
        }
        Self {
            classes,
            interval: Some((x as f64, x as f64)),
        }
    }
    // Round bounds outward, and include input/output denormal flushing. Keeping both
    // zero signs is deliberate: arithmetic rounding and FTZ can introduce either.
    fn bounds(lo: f64, hi: f64) -> Self {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Self::TOP;
        }
        let mut l = lo as f32;
        let mut h = hi as f32;
        if (l as f64) > lo {
            l = l.next_down();
        }
        if (h as f64) < hi {
            h = h.next_up();
        }
        let mut classes = 0;
        if l == f32::NEG_INFINITY {
            classes |= NINF;
        }
        if h == f32::INFINITY {
            classes |= PINF;
        }
        if l < f32::MIN_POSITIVE && h > -f32::MIN_POSITIVE {
            classes |= SUB | PZERO | NZERO;
            l = l.min(0.0);
            h = h.max(0.0);
        }
        Self {
            classes,
            interval: Some((l as f64, h as f64)),
        }
    }
    // DXIL sqrt and reciprocal need not be correctly rounded. Widen four f32
    // steps beyond the directed bounds, also covering a divide implemented as
    // multiply-by-reciprocal. See DirectXShaderCompiler/docs/DXIL.rst and the
    // Direct3D 11 floating-point rules. FTZ is included by bounds().
    fn approximate(lo: f64, hi: f64) -> Self {
        let r = Self::bounds(lo, hi);
        let Some((lo, hi)) = r.interval else { return r };
        let (mut lo, mut hi) = (lo as f32, hi as f32);
        for _ in 0..4 {
            lo = lo.next_down();
            hi = hi.next_up();
        }
        Self::bounds(lo as f64, hi as f64)
    }
    fn join(self, rhs: Self) -> Self {
        let interval = match (self.interval, rhs.interval) {
            (Some((a, b)), Some((c, d))) => Some((a.min(c), b.max(d))),
            (a, b) => a.or(b),
        };
        Self {
            classes: self.classes | rhs.classes,
            interval,
        }
    }
    fn widen(self, rhs: Self) -> Self {
        let mut joined = self.join(rhs);
        if let (Some((a, b)), Some((c, d))) = (self.interval, joined.interval) {
            if c < a || d > b {
                joined = joined.join(Self::bounds(
                    if c < a { f64::NEG_INFINITY } else { a },
                    if d > b { f64::INFINITY } else { b },
                ));
            }
        }
        joined
    }
    fn finite(self) -> bool {
        self != Self::BOTTOM && self.classes & (NAN | PINF | NINF) == 0
    }
    fn nonzero(self) -> bool {
        // Subnormals are not a nonzero proof on a host that flushes inputs.
        self.finite()
            && self.classes & (PZERO | NZERO | SUB) == 0
            && self.interval.is_some_and(|(l, h)| l > 0.0 || h < 0.0)
    }
    fn positive(self) -> bool {
        self.finite() && self.classes & NZERO == 0 && self.interval.is_some_and(|(l, _)| l >= 0.0)
    }
    fn neg(self) -> Self {
        let mut c = self.classes & (NAN | SUB);
        for (a, b) in [(PINF, NINF), (NINF, PINF), (PZERO, NZERO), (NZERO, PZERO)] {
            if self.classes & a != 0 {
                c |= b;
            }
        }
        Self {
            classes: c,
            interval: self.interval.map(|(l, h)| (-h, -l)),
        }
    }
    fn abs(self) -> Self {
        let mut r = self;
        r.classes &= !(NINF | NZERO);
        if self.classes & NINF != 0 {
            r.classes |= PINF;
        }
        if self.classes & NZERO != 0 {
            r.classes |= PZERO;
        }
        r.interval = self.interval.map(|(l, h)| {
            (
                if l <= 0.0 && h >= 0.0 {
                    0.0
                } else {
                    l.abs().min(h.abs())
                },
                l.abs().max(h.abs()),
            )
        });
        r
    }
    fn reciprocal(self) -> Self {
        if self == Self::BOTTOM {
            return self;
        }
        let mut r = Self {
            classes: self.classes & NAN,
            interval: None,
        };
        if let Some((l, h)) = self.interval {
            if l < 0.0 {
                r = r.join(Self::approximate(
                    if h >= 0.0 { f64::NEG_INFINITY } else { 1.0 / h },
                    1.0 / l,
                ));
            }
            if h > 0.0 {
                r = r.join(Self::approximate(
                    1.0 / h,
                    if l <= 0.0 { f64::INFINITY } else { 1.0 / l },
                ));
            }
        }
        if self.classes & PZERO != 0 {
            r = r.join(Self::constant(f32::INFINITY));
        }
        if self.classes & NZERO != 0 {
            r = r.join(Self::constant(f32::NEG_INFINITY));
        }
        r
    }
    fn sqrt(self, reciprocal: bool) -> Self {
        if self == Self::BOTTOM {
            return self;
        }
        let mut r = Self {
            classes: self.classes & NAN,
            interval: None,
        };
        if let Some((l, h)) = self.interval {
            if l < 0.0 {
                r.classes |= NAN;
            }
            if h >= 0.0 {
                // A square root is nonnegative apart from the sign of zero. Use
                // outward approximate bounds for sqrt; rsqrt keeps a broad numeric
                // envelope because its accuracy contract is relative, not exact.
                let mut numeric = Self::approximate(l.max(0.0).sqrt(), h.sqrt());
                if let Some((lo, hi)) = &mut numeric.interval {
                    *lo = lo.max(0.0);
                    *hi = hi.max(0.0);
                }
                if reciprocal {
                    numeric = Self::bounds(
                        0.0,
                        if l > 0.0 {
                            f32::MAX as f64
                        } else {
                            f64::INFINITY
                        },
                    );
                    if self.classes & NZERO != 0 {
                        numeric = numeric.join(Self::constant(f32::NEG_INFINITY));
                    }
                }
                r = r.join(numeric);
            }
        }
        r
    }
    fn binary(self, rhs: Self, op: Bin) -> Self {
        if self == Self::BOTTOM || rhs == Self::BOTTOM {
            return Self::BOTTOM;
        }
        if matches!(op, Bin::Sub) && self == Self::constant(-0.0) {
            return rhs.neg();
        }
        if matches!(op, Bin::SDiv) && self == Self::constant(1.0) {
            return rhs.reciprocal();
        }
        if !self.finite() || !rhs.finite() {
            return Self::TOP;
        }
        let (a, b) = self.interval.unwrap();
        let (c, d) = rhs.interval.unwrap();
        match op {
            Bin::Add => Self::bounds(a + c, b + d),
            Bin::Sub => Self::bounds(a - d, b - c),
            Bin::Mul => {
                let v = [a * c, a * d, b * c, b * d];
                Self::bounds(
                    v.into_iter().fold(f64::INFINITY, f64::min),
                    v.into_iter().fold(f64::NEG_INFINITY, f64::max),
                )
            }
            Bin::SDiv if c > 0.0 || d < 0.0 => {
                // Reciprocal may underflow/flush even when the exact quotient does
                // not. Include that intermediate zero instead of proving nonzero.
                self.binary(Self::approximate(1.0 / d, 1.0 / c), Bin::Mul)
            }
            _ => Self::TOP,
        }
    }
    fn minmax(self, rhs: Self, max: bool) -> Self {
        if self == Self::BOTTOM || rhs == Self::BOTTOM {
            return Self::BOTTOM;
        }
        let mut r = Self::BOTTOM;
        if let (Some((a, b)), Some((c, d))) = (self.interval, rhs.interval) {
            r = if max {
                Self::bounds(a.max(c), b.max(d))
            } else {
                Self::bounds(a.min(c), b.min(d))
            };
        }
        // DXIL min/max return the number if exactly one input is NaN.
        if self.classes & NAN != 0 {
            r = r.join(Self {
                classes: rhs.classes & !NAN,
                ..rhs
            });
        }
        if rhs.classes & NAN != 0 {
            r = r.join(Self {
                classes: self.classes & !NAN,
                ..self
            });
        }
        if self.classes & rhs.classes & NAN != 0 {
            r.classes |= NAN;
        }
        r
    }
    fn unary(self, code: u64) -> Self {
        if self == Self::BOTTOM {
            return self;
        }
        match code {
            6 => self.abs(),
            // DXIL Saturate(NaN) is zero (DXIL.rst, floating point rules).
            7 => Self::bounds(0.0, 1.0),
            22 if self.finite() => Self::bounds(0.0, 1.0),
            26..=29 if self.finite() => {
                let (l, h) = self.interval.unwrap();
                Self::bounds(l.floor(), h.ceil())
            }
            24 | 25 => self.sqrt(code == 25),
            _ => Self::TOP,
        }
    }
}

impl Module {
    /// Only for a range guaranteed by decoding a declared numeric format, never a
    /// descriptor or value observed in a capture. Resource loads otherwise stay top.
    pub(crate) fn normalized_range(&mut self, value: V, signed: bool) {
        self.range_sources
            .insert(value, Fact::bounds(if signed { -1.0 } else { 0.0 }, 1.0));
    }
    pub(crate) fn remember_legacy(&mut self, result: V, a: V, b: V, product: V, az: V, bz: V) {
        self.legacy_products.push((result, a, b, product, az, bz));
    }
    /// A legacy product lowered in the host-RDNA form `select(test == 0, +0, product)`,
    /// where `test` is `min(|a|, |b|)` or a factor known bounded. That form already
    /// takes a zero's sign as the plain product gives it; the reduction keeps that
    /// semantics and only drops what the analysis proves unneeded.
    pub(crate) fn remember_legacy_rdna(&mut self, result: V, a: V, b: V, product: V, test: V) {
        self.legacy_rdna.push((result, a, b, product, test));
    }
    fn range_value(&self, facts: &[Fact], v: V) -> Fact {
        if let Some(&fact) = self.range_sources.get(&v) {
            return fact;
        }
        if let Some(x) = self.float_k(v) {
            return Fact::constant(x);
        }
        // Integer constants can carry f32 bits across untyped register phis.
        if let Some((32, bits)) = self.int_k(v) {
            return Fact::constant(f32::from_bits(bits as u32));
        }
        match v {
            V::Inst(i) => facts[i as usize],
            _ => Fact::TOP,
        }
    }
    fn range_transfer(&self, facts: &[Fact], i: usize) -> Fact {
        let inst = &self.insts[i];
        let of = |v| self.range_value(facts, v);
        match &inst.op {
            // Track a round-trip bitcast as well as float SSA; arbitrary integer operations
            // remain top, never interpreting integer arithmetic as float arithmetic.
            Op::Cast(Cast::Bitcast, x) => of(*x),
            Op::Select(_, a, b) => of(*a).join(of(*b)),
            Op::Phi(xs) if !xs.is_empty() => {
                xs.iter().fold(Fact::BOTTOM, |r, (v, _)| r.join(of(*v)))
            }
            _ if self.types[inst.ty.0 as usize] != TypeDef::Float => Fact::TOP,
            Op::Cast(Cast::UiToFp | Cast::SiToFp, x) => {
                let Some(bits) = self.int_bits(self.type_of(*x)) else {
                    return Fact::TOP;
                };
                let signed = matches!(inst.op, Op::Cast(Cast::SiToFp, _));
                let bound = 2f64.powi((bits - u32::from(signed)) as i32);
                Fact::bounds(if signed { -bound } else { 0.0 }, bound)
            }
            Op::Bin(op, a, b) => of(*a).binary(of(*b), *op),

            Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => {
                let Some((_, code)) = args.first().and_then(|v| self.int_k(*v)) else {
                    return Fact::TOP;
                };
                match (code, &args[1..]) {
                    (6 | 7 | 22 | 24..=29, [x]) => of(*x).unary(code),
                    (35 | 36, [a, b]) => of(*a).minmax(of(*b), code == 35),
                    (46, [a, b, c]) => {
                        // Bounding the exact product by rounded outward endpoints and then
                        // adding bounds the fused result too, including overflow cancellation.
                        of(*a).binary(of(*b), Bin::Mul).binary(of(*c), Bin::Add)
                    }
                    _ => Fact::TOP,
                }
            }
            _ => Fact::TOP,
        }
    }
    fn ranges(&self) -> Vec<Fact> {
        let mut facts = vec![Fact::BOTTOM; self.insts.len()];
        let mut round = 0;
        loop {
            let mut changed = false;
            for i in 0..facts.len() {
                let next = self.range_transfer(&facts, i);
                let next = if round >= 8 {
                    facts[i].widen(next)
                } else {
                    facts[i].join(next)
                };
                changed |= next != facts[i];
                facts[i] = next;
            }
            if !changed {
                break;
            }
            round += 1;
        }
        facts
    }
    pub(crate) fn reduce_legacy_ranges(&mut self) {
        if self.legacy_products.is_empty() && self.legacy_rdna.is_empty() {
            return;
        }
        let facts = self.ranges();
        let mut replacements = std::collections::HashMap::new();
        for (result, a, b, product, test) in std::mem::take(&mut self.legacy_rdna) {
            let (fa, fb) = (self.range_value(&facts, a), self.range_value(&facts, b));
            // With the zero's sign as the plain product's (this form's semantics), the
            // product differs from the plain one only where one factor is 0 and the other
            // an infinity or no number.
            if fa.finite() && fb.finite() {
                RDNA_CENSUS[0].fetch_add(1, Relaxed);
                replacements.insert(result, product);
            } else if fa.finite() || fb.finite() {
                // Only the finite factor's zero matters: test it alone.
                let finite = if fa.finite() { a } else { b };
                if let V::Inst(t) = test
                    && let Op::Cmp(_, ref mut x, _) = self.insts[t as usize].op
                {
                    *x = finite;
                    RDNA_CENSUS[1].fetch_add(1, Relaxed);
                }
            } else {
                RDNA_CENSUS[2].fetch_add(1, Relaxed);
            }
        }
        for (result, a, b, product, az, bz) in std::mem::take(&mut self.legacy_products) {
            let (fa, fb) = (self.range_value(&facts, a), self.range_value(&facts, b));
            let proof = proof(fa, fb, a == b);
            CENSUS[proof].fetch_add(1, Relaxed);
            let V::Inst(i) = result else { unreachable!() };
            if proof == 0 {
                let reason = if a == b {
                    0
                } else if fa.nonzero() && fb.nonzero() {
                    1
                } else {
                    2
                };
                PLAIN_CENSUS[reason].fetch_add(1, Relaxed);
                // Neither operand can be zero (including DAZ), or both are finite,
                // nonnegative and cannot be -0. Otherwise a square has positive zero.
                // Retain the original multiply: no fma, no changed NaN payload selection,
                // and no canonicalization of negative underflow from nonzero operands.
                replacements.insert(result, product);
            } else if proof == 3 {
                // Same-sign finite domains: every nonzero product is nonnegative.
                // abs changes only the unwanted -0 of a zero operand, including FTZ;
                // negative underflow from opposite-sign nonzero factors cannot occur.
                let (f32t, i32t) = (self.float(), self.int(32));
                let ty = self.func_ty(f32t, vec![i32t, f32t]);
                self.ptr(ty);
                let V::Func(f) =
                    self.function("dx.op.unary.f32", ty, Some(super::Attr::ReadNone), false)
                else {
                    unreachable!()
                };
                let opcode = self.i32(6);
                self.insts[i as usize].op = Op::Call(f, vec![opcode, product]);
            } else if proof < 3 {
                if let Op::Select(ref mut condition, _, _) = self.insts[i as usize].op {
                    // The omitted operand is finite and nonzero even under DAZ. Only
                    // the other operand can trigger the legacy +0 override.
                    *condition = if proof == 1 { az } else { bz };
                }
            }
        }
        for inst in &mut self.insts {
            super::opt::map_operands(&mut inst.op, |v| replacements.get(&v).copied().unwrap_or(v));
        }
        // What became dead goes with the module's own clean-up (`optimise`, `DEAD`), after
        // its value reuse: dropped here, a handle made in a dominating block for a guard
        // alone would go before the reuse could make its copies in later blocks one value.
        if super::super::shader_opt() & super::opt::DEAD == 0 {
            self.drop_dead();
        }
    }
}
/// Legacy products in the host-RDNA form: made plain, tested on one factor, left as they were.
pub(crate) static RDNA_CENSUS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(crate) fn rdna_census() -> [u64; 3] {
    RDNA_CENSUS.each_ref().map(|c| c.load(Relaxed))
}

fn proof(a: Fact, b: Fact, same: bool) -> usize {
    if same || a.nonzero() && b.nonzero() || a.positive() && b.positive() {
        0
    } else if b.nonzero() {
        1
    } else if a.nonzero() {
        2
    } else if a.finite()
        && b.finite()
        && matches!((a.interval,b.interval),
        (Some((al,ah)),Some((bl,bh))) if al >= 0.0 && bl >= 0.0 || ah <= 0.0 && bh <= 0.0)
    {
        3
    } else {
        4
    }
}
#[cfg(test)]
mod tests {
    use super::super::{Term, pred};
    use super::*;
    const EDGES: &[u32] = &[
        0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000, 0x3f800000,
        0xbf800000, 0x3f000000, 0xbf000000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
        0x7fc00001, 0xffc12345, 0x7f800001, 0xff800042,
    ];
    fn contains(f: Fact, x: f32) -> bool {
        let flag = if x.is_nan() {
            NAN
        } else if x == f32::INFINITY {
            PINF
        } else if x == f32::NEG_INFINITY {
            NINF
        } else if x == 0.0 {
            if x.is_sign_negative() { NZERO } else { PZERO }
        } else if x.is_subnormal() {
            SUB
        } else {
            0
        };
        (flag == 0 || f.classes & flag != 0)
            && (x.is_nan()
                || f.interval
                    .is_some_and(|(l, h)| l <= x as f64 && x as f64 <= h))
    }
    fn flush(x: f32, ftz: bool) -> f32 {
        if ftz && x.is_subnormal() {
            f32::from_bits(x.to_bits() & 0x80000000)
        } else {
            x
        }
    }
    #[test]
    fn classes_join_and_widen() {
        for &bits in EDGES {
            assert!(contains(
                Fact::constant(f32::from_bits(bits)),
                f32::from_bits(bits)
            ));
        }
        let a = Fact::constant(-0.0);
        let b = Fact::constant(0.0);
        assert_eq!(a.join(b).classes, PZERO | NZERO);
        assert_eq!(a.join(Fact::BOTTOM), a);
        let f = Fact::bounds(1.0, 2.0).widen(Fact::bounds(0.0, 3.0));
        assert_eq!(f.interval, Fact::TOP.interval);
        assert!(contains(f, f32::NEG_INFINITY) && contains(f, f32::INFINITY));
        assert!(!Fact::constant(f32::from_bits(1)).nonzero());
        assert!(!Fact::BOTTOM.finite());
    }
    #[test]
    fn transfers_enclose_ieee_and_flushed_edges() {
        for &a in EDGES {
            for &b in EDGES {
                for ftz in [false, true] {
                    let (x, y) = (flush(f32::from_bits(a), ftz), flush(f32::from_bits(b), ftz));
                    let (fa, fb) = (
                        Fact::constant(f32::from_bits(a)),
                        Fact::constant(f32::from_bits(b)),
                    );
                    for (op, z) in [
                        (Bin::Add, x + y),
                        (Bin::Sub, x - y),
                        (Bin::Mul, x * y),
                        (Bin::SDiv, x / y),
                    ] {
                        assert!(
                            contains(fa.binary(fb, op), flush(z, ftz)),
                            "{op:?} {a:x} {b:x} {ftz}"
                        );
                    }
                    for (code, z) in [
                        (6, x.abs()),
                        (22, x - x.floor()),
                        (24, x.sqrt()),
                        (25, 1.0 / x.sqrt()),
                        (27, x.floor()),
                    ] {
                        assert!(
                            contains(fa.unary(code), flush(z, ftz)),
                            "unary {code} {a:x} {ftz}"
                        );
                    }
                    assert!(contains(fa.neg(), -x));
                }
            }
        }
    }
    #[test]
    fn each_legacy_proof_is_bit_exact_with_daz_and_ftz() {
        let mut seen = [false; 5];
        for &a in EDGES {
            for &b in EDGES {
                let (fa, fb) = (
                    Fact::constant(f32::from_bits(a)),
                    Fact::constant(f32::from_bits(b)),
                );
                for same in [false, true] {
                    if same && a != b {
                        continue;
                    }
                    let p = proof(fa, fb, same);
                    seen[p] = true;
                    for daz in [false, true] {
                        for ftz in [false, true] {
                            let (x, y) =
                                (flush(f32::from_bits(a), daz), flush(f32::from_bits(b), daz));
                            // Use the same product bits: every emitted form retains this operation,
                            // so NaN payload propagation is identical even for signalling payloads.
                            let product = flush(x * y, ftz);
                            let original = if x == 0.0 || y == 0.0 { 0.0 } else { product };
                            let rewritten = match p {
                                0 => product,
                                1 => {
                                    if x == 0.0 {
                                        0.0
                                    } else {
                                        product
                                    }
                                }
                                2 => {
                                    if y == 0.0 {
                                        0.0
                                    } else {
                                        product
                                    }
                                }
                                3 => product.abs(),
                                _ => original,
                            };
                            assert_eq!(
                                original.to_bits(),
                                rewritten.to_bits(),
                                "proof {p}: {a:x} {b:x} DAZ {daz} FTZ {ftz}"
                            );
                        }
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|s| s));
        let x = -f32::MIN_POSITIVE;
        let y = f32::MIN_POSITIVE;
        assert_eq!((x * y).to_bits(), 0x80000000);
        // Adding +0 after an underflowing product loses its sign.
        assert_ne!((x * y + 0.0).to_bits(), (x * y).to_bits());
        assert_eq!(proof(Fact::TOP, Fact::TOP, false), 4);
    }
    fn legacy(m: &mut Module, b: usize, a: V, c: V) -> V {
        let zero = m.f32(0);
        let product = m.bin(b, Bin::Mul, a, c);
        let az = m.cmp(b, pred::OEQ, a, zero);
        let bz = m.cmp(b, pred::OEQ, c, zero);
        let cond = m.bin(b, Bin::Or, az, bz);
        let r = m.select(b, cond, zero, product);
        m.remember_legacy(r, a, c, product, az, bz);
        r
    }
    #[test]
    fn completed_phis_converge_and_unknown_backedges_stay_unknown() {
        let mut m = Module::default();
        let entry = m.new_block();
        let loop_b = m.new_block();
        let f = m.float();
        let zero = m.f32(0);
        let one = m.f32(1f32.to_bits());
        let phi = m.phi(loop_b, f);
        let next = m.bin(loop_b, Bin::Add, phi, one);
        m.set_phi(phi, vec![(zero, entry), (next, loop_b)]);
        let facts = m.ranges();
        let fact = m.range_value(&facts, phi);
        assert!(contains(fact, 0.0) && contains(fact, f32::INFINITY));
        let unknown = m.undef(f);
        m.set_phi(phi, vec![(one, entry), (unknown, loop_b)]);
        assert_eq!(m.range_value(&m.ranges(), phi), Fact::TOP);
        let empty = m.phi(loop_b, f);
        assert_eq!(m.range_value(&m.ranges(), empty), Fact::TOP);
    }
    #[test]
    fn emitted_rewrites_and_unknown_fallback() {
        for (a, b, want) in [
            (2.0, 3.0, 0),
            (f32::NAN, 2.0, 1),
            (2.0, f32::NAN, 2),
            (-0.0, 0.0, 3),
            (f32::INFINITY, 0.0, 4),
        ] {
            let mut m = Module::default();
            let block = m.new_block();
            let a = m.f32(a.to_bits());
            let b = m.f32(b.to_bits());
            let r = legacy(&mut m, block, a, b);
            let f = m.float();
            let ptr = m.ptr(f);
            let output = m.undef(ptr);
            m.store(block, output, r);
            m.terminate(block, Term::Ret);
            m.reduce_legacy_ranges();
            // (What became dead goes with the module's clean-up, as `optimise` does after.)
            m.drop_dead();
            let V::Inst(i) = r else { unreachable!() };
            match want {
                0 => assert!(!m.blocks[block].body.contains(&i)),
                1 | 2 => {
                    let Op::Select(V::Inst(cond), _, _) = m.insts[i as usize].op else {
                        panic!()
                    };
                    assert!(matches!(m.insts[cond as usize].op, Op::Cmp(..)));
                }
                3 => assert!(matches!(m.insts[i as usize].op, Op::Call(..))),
                _ => {
                    let Op::Select(V::Inst(cond), _, _) = m.insts[i as usize].op else {
                        panic!()
                    };
                    assert!(matches!(m.insts[cond as usize].op, Op::Bin(Bin::Or, ..)));
                }
            }
        }
    }
    #[test]
    fn range_switch_is_in_cache_switch_inventory() {
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_RANGE")
        );
    }
}

#[cfg(test)]
mod transfer_tests {
    use super::*;
    #[test]
    fn clamp_conversions_sources_and_bit_phis() {
        let clamp = Fact::TOP
            .minmax(Fact::constant(-1.0), true)
            .minmax(Fact::constant(1.0), false);
        assert!(clamp.finite());
        assert_eq!(clamp.interval, Some((-1.0, 1.0)));
        assert!(Fact::TOP.unary(7).finite());
        let mut m = Module::default();
        let b = m.new_block();
        let f = m.float();
        let i = m.int(32);
        let unknown = m.undef(i);
        let signed = m.cast(b, Cast::SiToFp, unknown, f);
        let unsigned = m.cast(b, Cast::UiToFp, unknown, f);
        let a = m.i32(1f32.to_bits());
        let c = m.i32(2f32.to_bits());
        let phi = m.phi(b, i);
        m.set_phi(phi, vec![(a, b), (c, b)]);
        let result = m.cast(b, Cast::Bitcast, phi, f);
        let facts = m.ranges();
        assert!(m.range_value(&facts, signed).finite());
        assert!(m.range_value(&facts, unsigned).finite());
        assert_eq!(m.range_value(&facts, result).interval, Some((1.0, 2.0)));
        let input = m.undef(f);
        assert_eq!(m.range_value(&facts, input), Fact::TOP);
        // A synthetic declared normalized source, not a captured input value.
        let normalized = m.cast(b, Cast::Bitcast, unknown, f);
        m.normalized_range(normalized, false);
        assert_eq!(
            m.range_value(&m.ranges(), normalized).interval,
            Some((0.0, 1.0))
        );
    }
    #[test]
    fn random_arithmetic_and_fma_enclosures() {
        let mut state = 0x9e3779b9u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f32::from_bits(state)
        };
        for _ in 0..100_000 {
            let (a, b, c) = (next(), next(), next());
            let (fa, fb, fc) = (Fact::constant(a), Fact::constant(b), Fact::constant(c));
            for (f, x) in [
                (fa.binary(fb, Bin::Mul), a * b),
                (fa.binary(fb, Bin::Add), a + b),
                (fa.binary(fb, Bin::Sub), a - b),
                (fa.binary(fb, Bin::SDiv), a / b),
                (
                    fa.binary(fb, Bin::Mul).binary(fc, Bin::Add),
                    a.mul_add(b, c),
                ),
                (fa.minmax(fb, false), a.min(b)),
                (fa.minmax(fb, true), a.max(b)),
            ] {
                if x.is_nan() {
                    assert_ne!(f.classes & NAN, 0);
                } else {
                    assert!(
                        f.interval
                            .is_some_and(|(l, h)| l <= x as f64 && x as f64 <= h),
                        "{a} {b} {c} -> {x} in {f:?}"
                    );
                }
            }
        }
    }
    #[test]
    fn approximate_reciprocal_includes_intermediate_flush() {
        let large = Fact::constant(f32::MAX);
        let quotient = large.binary(large, Bin::SDiv);
        assert!(!quotient.nonzero());
        let (lo, hi) = quotient.interval.unwrap();
        assert!(lo <= 0.0 && hi >= 1.0);
        let r = Fact::approximate(f32::MIN_POSITIVE as f64, f32::MIN_POSITIVE as f64);
        assert!(r.classes & (SUB | PZERO | NZERO) != 0);
    }
}
