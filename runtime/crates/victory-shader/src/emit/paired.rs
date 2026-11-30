//! xseriesrecomp: the paired form of console wave64 compute programs on a host of 32-lane
//! waves. A child module of [`super::lower`] so it shares the emitter's private state: the
//! methods here are the other lane of each instruction of the same lowering.
//!
//! Adapted from the equivalent lowering in the public fork (GPL-3.0-or-later); see
//! THIRD_PARTY_NOTICES.md. No disassembly or title data is copied: this follows the runtime's
//! own emitter and the observable behaviour of the two forms.

use std::collections::{HashMap, HashSet};

use super::super::bitcode::{Attr, Bin, pred};
use super::super::shader::flags;
use super::{Fields, Inst, Lower, MaskData, Reg, Stop, Val, V, Value, Why};
use crate::gfx10::Operand;
use crate::ir::Program;
use crate::resource::{Resources, Site};
use crate::structure::Bool;

/// xseriesrecomp: what the lowering keeps per console lane, for [`with_paired_lanes`]. Each
/// host thread runs two lanes of one console wave; the state for the lane being lowered is
/// swapped with this when [`Lower::swap_lanes`] moves to the other one. Scalar values are the
/// same in both lanes but are kept so the swap leaves them unchanged.
#[derive(Default)]
pub(super) struct LaneState {
    pub(super) vals: HashMap<Value, Val>,
    pub(super) floats: HashMap<Value, V>,
    pub(super) bools: HashMap<(usize, Bool), V>,
    pub(super) lane_bits: HashMap<Value, V>,
    pub(super) lane_fail: HashMap<Value, Why>,
    pub(super) mask_phis: HashMap<Value, V>,
    pub(super) pending_masks: Vec<(V, usize, usize)>,
    pub(super) data_phis: Vec<(V, usize, usize)>,
    pub(super) handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    pub(super) strides: HashMap<(usize, Site, u8), V>,
    pub(super) clane: Option<V>,
}

/// xseriesrecomp: scalars each console lane has its own of in the paired form: the offsets a
/// waterfall loop reads at its first lane and everything scalar code and joins make of them.
/// A branch may take only one of a thread's two lanes where its condition is uniform over the
/// wave but not one of these per-lane scalars.
pub(super) fn lane_scalars(p: &Program, res: &Resources) -> HashSet<Value> {
    let mut own: HashSet<Value> = res.waterfall.reads.iter().copied().collect();
    if own.is_empty() {
        return own;
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let before = own.len();
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !matches!(phi.reg, crate::ir::Reg::V(_)) && phi.args.iter().any(|a| own.contains(a)) {
                    own.insert(phi.value);
                }
            }
            for inst in &block.insts {
                if matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. })
                    && inst.reads.iter().any(|r| own.contains(&r.1))
                {
                    own.extend(inst.writes.iter().map(|w| w.1));
                }
            }
        }
        if own.len() == before {
            return own;
        }
    }
}

/// xseriesrecomp: the paired form maps one console wave of 64 lanes onto one host wave of 32,
/// host lane n running console lanes n and n + 32. Every per-lane branch is taken by the whole
/// wave with EXEC as each lane's guard, so control flow is the same in all threads of a host
/// wave and the program's barriers are reached as on the console. Cross-lane reads reach any
/// of the 64 lanes through the host wave's own operations on either half. The only barriers
/// added are between dependent group-shared accesses: a fence keeps one thread's access from
/// moving past another's, but no thread waits for another. This is exact only where the caller
/// has made the per-lane branches wave-wide (`structure_wide`) and the group's console waves
/// are full; the caller refuses the other programs.
pub(crate) fn with_paired_lanes<R>(f: impl FnOnce() -> R) -> R {
    let was = super::PAIRED.replace(true);
    let r = f();
    super::PAIRED.set(was);
    r
}

impl<'a> Lower<'a> {
    /// xseriesrecomp: makes the other console lane of this thread the one being lowered.
    pub(super) fn swap_lanes(&mut self) {
        let Some(t) = self.twin.as_deref_mut() else {
            return;
        };
        std::mem::swap(&mut self.vals, &mut t.vals);
        std::mem::swap(&mut self.floats, &mut t.floats);
        std::mem::swap(&mut self.bools, &mut t.bools);
        std::mem::swap(&mut self.lane_bits, &mut t.lane_bits);
        std::mem::swap(&mut self.lane_fail, &mut t.lane_fail);
        std::mem::swap(&mut self.mask_phis, &mut t.mask_phis);
        std::mem::swap(&mut self.pending_masks, &mut t.pending_masks);
        std::mem::swap(&mut self.data_phis, &mut t.data_phis);
        std::mem::swap(&mut self.handles, &mut t.handles);
        std::mem::swap(&mut self.strides, &mut t.strides);
        std::mem::swap(&mut self.clane, &mut t.clane);
        self.upper = !self.upper;
    }

    /// xseriesrecomp: runs `f` for each console lane of this thread, the lower one first,
    /// leaving the lane being lowered as it was.
    pub(super) fn both<T>(&mut self, mut f: impl FnMut(&mut Self) -> Result<T, Why>) -> Result<[T; 2], Why> {
        let was = self.upper;
        if was {
            self.swap_lanes();
        }
        let lo = f(self);
        self.swap_lanes();
        let hi = f(self);
        if !was {
            self.swap_lanes();
        }
        Ok([lo?, hi?])
    }

    /// xseriesrecomp: records `lo` as the lower lane's value of `v`, `hi` as the upper's.
    pub(super) fn put_lanes(&mut self, v: Value, lo: Val, hi: Val) {
        let (mine, other) = if self.upper { (hi, lo) } else { (lo, hi) };
        self.vals.insert(v, mine);
        if let Some(t) = self.twin.as_deref_mut() {
            t.vals.insert(v, other);
        }
    }

    /// xseriesrecomp: the values a whole-wave section leaves, in the paired form. A value
    /// over the wave's lanes is made from both lanes of every thread; a value a lane owns is
    /// made once per lane.
    pub(super) fn paired_section_inst(&mut self, b: usize, i: usize, start: usize) {
        use super::super::wave::Shape;
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let shape = match self.section_out.contains(&w) {
                true => self.sections[&b][&start].shapes.get(&w).copied(),
                false => None,
            };
            let made = match shape {
                None => Err(UNKNOWN),
                Some(sh @ (Shape::Active(..) | Shape::Prefix(..))) => self.paired_shape(sh),
                // xseriesrecomp: a 64-bit float sum takes both lanes of each thread, not
                // one host-wave sum per lane; the fork's `Sum64` is our `ActiveF64`.
                Some(Shape::ActiveF64(lo, hi, mask, high)) => self.paired_sum64(high, lo, hi, mask),
                Some(sh) => self.both(|l| l.shape(sh, false)),
            };
            match made {
                Ok([lo, hi]) => self.put_lanes(w, Val::I32(lo), Val::I32(hi)),
                Err(why) => self.put_lanes(w, Val::Missing(why), Val::Missing(why)),
            }
        }
    }

    /// xseriesrecomp: a reduction or prefix of a whole-wave section, over the console wave's
    /// 64 lanes: one host-wave operation over the lower lanes and one over the upper lanes,
    /// then the two results joined as the console joins its wave's two halves.
    pub(super) fn paired_shape(&mut self, shape: super::super::wave::Shape) -> Result<[V; 2], Why> {
        use super::super::wave::{Op, Shape};
        let (op, src, mask, ident, prefix) = match shape {
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::Prefix(op, src, mask, ident, inclusive) => (op, src, mask, ident, Some(inclusive)),
            _ => return Err("a whole-wave section value of another shape"),
        };
        let &m = self.x.st.masks.get(&mask).ok_or("a wave reduction's untracked mask")?;
        let c = self.cur;
        let [lo, hi] = self.both(|l| {
            let on = l.boolean(m, c)?;
            let x = l.i32_of(src)?;
            let id = l.s.m.i32(ident);
            Ok(l.s.m.select(c, on, x, id))
        })?;
        self.s.flags |= flags::WAVE_OPS;
        // xseriesrecomp: a sum of 16-bit floats rounds at each tree step, so the tree is
        // exact only where all host lanes run; the paired form here refuses that case.
        if op == Op::AddH {
            return Err("a 16-bit float wave sum in paired lanes");
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (lo, hi) = if float { (self.as_float(lo), self.as_float(hi)) } else { (lo, hi) };
        let r = match prefix {
            Some(inclusive) => {
                let mine = self.host_wave_op(op, lo, float, Some(inclusive))?;
                let theirs = self.host_wave_op(op, hi, float, Some(inclusive))?;
                let below = self.host_wave_op(op, lo, float, None)?;
                [mine, self.s.m.bin(c, Bin::Add, theirs, below)]
            }
            None => {
                let lo = self.host_wave_op(op, lo, float, None)?;
                let hi = self.host_wave_op(op, hi, float, None)?;
                let r = self.join_halves(op, lo, hi, float);
                [r, r]
            }
        };
        Ok(if float { r.map(|x| self.as_int(x)) } else { r })
    }

    /// xseriesrecomp: `op` over this host wave's active lanes; `prefix` asks for the sum of
    /// the lanes below each lane (`Some(true)`: and the lane's own). The same host operations
    /// the ordinary lowering uses, kept here so the pair's two halves are lowered separately.
    pub(super) fn host_wave_op(
        &mut self,
        op: super::super::wave::Op,
        arg: V,
        float: bool,
        prefix: Option<bool>,
    ) -> Result<V, Why> {
        use super::super::wave::Op;
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        Ok(match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    self.s.m.bin(c, Bin::Add, r, arg)
                } else {
                    r
                }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s.op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, k, u])
            }
        })
    }

    /// xseriesrecomp: joins the lower and upper lanes' results of `op` into the console
    /// wave's result.
    pub(super) fn join_halves(&mut self, op: super::super::wave::Op, lo: V, hi: V, float: bool) -> V {
        use super::super::wave::Op;
        let c = self.cur;
        let (ty, sfx) = if float { (self.s.t.f32, "f32") } else { (self.s.t.i32, "i32") };
        match op {
            Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
            Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
            Op::And => self.s.m.bin(c, Bin::And, lo, hi),
            Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
            _ => {
                // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                let code = match op {
                    Op::MaxF => 35,
                    Op::MinF => 36,
                    Op::MinU => 40,
                    Op::MaxU => 39,
                    Op::MinI => 38,
                    _ => 37,
                };
                self.s.op(c, &format!("binary.{sfx}"), Attr::ReadNone, ty, code, &[lo, hi])
            }
        }
    }

    /// xseriesrecomp: the 64-bit float wave sum of the console wave, dword `high`, given to
    /// both lanes of each thread. Each half of the wave is summed by one host wave operation
    /// on doubles, and the two sums are added as the console's halves are.
    pub(super) fn paired_sum64(&mut self, high: bool, lo: Value, hi: Value, mask: Value) -> Result<[V; 2], Why> {
        if self.mask_data == MaskData::None {
            return Err("a wave reduction in a mesh shader");
        }
        let key = (lo, hi, mask, self.cur);
        let d = match self.sums64.get(&key) {
            Some(&d) => d,
            None => {
                let &m = self.x.st.masks.get(&mask).ok_or("a wave reduction's untracked mask")?;
                let c = self.cur;
                let [x0, x1] = self.both(|l| {
                    let on = l.boolean(m, c)?;
                    let (dl, dh) = (l.i32_of(lo)?, l.i32_of(hi)?);
                    Ok(l.masked_double(on, dl, dh))
                })?;
                let (s0, s1) = (self.wave_sum_f64(x0), self.wave_sum_f64(x1));
                let total = self.s.m.bin(self.cur, Bin::Add, s0, s1);
                let (dl, dh) = self.split_double(total);
                self.sums64.insert(key, [dl, dh]);
                [dl, dh]
            }
        };
        let x = d[usize::from(high)];
        Ok([x, x])
    }

    /// xseriesrecomp: `on ? (lo, hi) : +0.0` as a double.
    fn masked_double(&mut self, on: V, lo: V, hi: V) -> V {
        let x = self.make_double(lo, hi);
        let z = self.s.m.i32(0);
        let zero = self.make_double(z, z);
        self.s.m.select(self.cur, on, x, zero)
    }

    /// xseriesrecomp: `WaveActiveSum` of the double `x` over this host wave's active lanes.
    fn wave_sum_f64(&mut self, x: V) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let f64t = self.s.m.double();
        let (sum, signed) = (self.s.m.i8(0), self.s.m.i8(0));
        self.s.op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[x, sum, signed])
    }

    /// xseriesrecomp: the double whose dwords are `lo` and `hi` (`dx.op.makeDouble`).
    fn make_double(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let f64t = self.s.m.double();
        self.s.flags |= flags::DOUBLES;
        self.s.op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo, hi])
    }

    /// xseriesrecomp: the low and high dwords of the double `d` (`dx.op.splitDouble`).
    fn split_double(&mut self, d: V) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let pair = self.s.m.named_struct("dx.types.splitdouble", vec![i32t, i32t]);
        let r = self.s.op(c, "splitDouble.f64", Attr::ReadNone, pair, 102, &[d]);
        (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1))
    }

    /// xseriesrecomp: instruction `i` of IR block `b` in the paired form, for both lanes of
    /// the thread. Scalar control and scalar memory writes happen once; a read of other lanes
    /// happens once with what both lanes hold. A group-shared access after another gets a
    /// fence first unless both read: what one lane wrote (or still read) must not move past
    /// the next access the console made.
    pub(super) fn paired_inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let name = inst.name();
        let once = matches!(inst.fields, Fields::Sopp { .. })
            || matches!(inst.fields, Fields::Smem { .. })
                && (name.contains("store") || name.contains("atomic"));
        if once {
            self.inst(b, i)?;
            self.mirror(inst);
            return Ok(());
        }
        let cross = match name {
            "v_readlane_b32" | "ds_bpermute_b32" => true,
            // xseriesrecomp: a waterfall loop's read is the lane's own dword, not a lane read.
            "v_readfirstlane_b32" => {
                !inst.writes.first().is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1))
            }
            _ => false,
        };
        if cross {
            if let Err(why) = self.paired_cross(inst, b, i) {
                for &(_, w) in &inst.writes {
                    self.put_lanes(w, Val::Missing(why), Val::Missing(why));
                }
            }
            return Ok(());
        }
        if matches!(inst.fields, Fields::Ds { .. })
            && !name.starts_with("ds_swizzle")
            && !name.contains("permute")
        {
            let write = !name.starts_with("ds_read");
            if write || self.lds_last != Some(false) {
                let (mode, void) = (self.s.m.i32(8), self.s.t.void);
                self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
            }
            self.lds_last = Some(write);
        }
        self.inst(b, i)?;
        self.swap_lanes();
        let r = self.inst(b, i);
        self.swap_lanes();
        r
    }

    /// xseriesrecomp: what `inst` wrote in the lane being lowered, for the other lane too
    /// (a scalar result is the same in both).
    fn mirror(&mut self, inst: &Inst) {
        let Some(t) = self.twin.as_deref_mut() else {
            return;
        };
        for &(_, w) in &inst.writes {
            if let Some(&v) = self.vals.get(&w) {
                t.vals.insert(w, v);
            }
        }
    }

    /// xseriesrecomp: an instruction that reads other lanes of the console wave:
    /// `v_readlane_b32`, `v_readfirstlane_b32` or `ds_bpermute_b32`. Host lane n's lower and
    /// upper values are console lanes n and n + 32; `pick` reads them from the named host
    /// lane and selects by the named console lane's upper bit.
    fn paired_cross(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        self.cross_lane(false)?;
        let c = self.cur;
        let (k31, k32, z) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(0));
        let pick = |l: &mut Self, lo: V, hi: V, at: V| {
            let host = l.s.m.bin(c, Bin::And, at, k31);
            let upper = l.s.m.bin(c, Bin::And, at, k32);
            let upper = l.s.m.cmp(c, pred::NE, upper, z);
            let (lo, hi) = (l.read_lane(lo, host), l.read_lane(hi, host));
            l.s.m.select(c, upper, hi, lo)
        };
        match inst.name() {
            "v_readlane_b32" => {
                let lane = self.src(inst, 1)?;
                let [lo, hi] = self.both(|l| l.src(inst, 0))?;
                let r = pick(self, lo, hi, lane);
                self.write_i(inst, r, None)?;
            }
            "v_readfirstlane_b32" => {
                let [(lo, in_lo), (hi, in_hi)] = self.both(|l| {
                    let x = l.src(inst, 0)?;
                    let guard = l.guard(b, i)?;
                    Ok(l.first_lane(x, guard))
                })?;
                // the first lane in EXEC is a lower one if there is one; with none, lane 0
                let hi = self.s.m.select(c, in_hi, hi, lo);
                let r = self.s.m.select(c, in_lo, lo, hi);
                self.write_i(inst, r, None)?;
            }
            _ => {
                // `ds_bpermute_b32`: each lane reads the lane its address names, which gives
                // its data, or 0 outside EXEC.
                let Fields::Ds {
                    dst: Some(Operand::Vector { reg, .. }),
                    addr: Some(addr),
                    data,
                    offset0,
                    offset1,
                    ..
                } = &inst.fields
                else {
                    return Err("a permute's operands");
                };
                let data = data.first().ok_or("a permute source")?;
                let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
                let [(from_lo, x_lo, g_lo), (from_hi, x_hi, g_hi)] = self.both(|l| {
                    let at = l.vgprs(inst, addr, 1)?[0];
                    let x = l.vgprs(inst, data, 1)?[0];
                    let guard = l.guard(b, i)?;
                    let (o, two) = (l.s.m.i32(offset), l.s.m.i32(2));
                    let at = l.s.m.bin(c, Bin::Add, at, o);
                    let from = l.s.m.bin(c, Bin::LShr, at, two);
                    let x = match guard {
                        Some(g) => l.s.m.select(c, g, x, z),
                        None => x,
                    };
                    Ok((from, x, guard))
                })?;
                let read = [pick(self, x_lo, x_hi, from_lo), pick(self, x_lo, x_hi, from_hi)];
                let guards = [g_lo, g_hi];
                let reg = *reg;
                self.both(|l| {
                    let n = usize::from(l.upper);
                    l.write(inst, Reg::V(reg), read[n], guards[n]);
                    Ok(())
                })?;
                return Ok(());
            }
        }
        self.mirror(inst);
        Ok(())
    }
}
