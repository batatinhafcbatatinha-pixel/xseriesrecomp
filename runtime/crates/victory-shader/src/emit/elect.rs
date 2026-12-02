//! `VICTORY_WAVE_FORM=1`: first-lane reads a console wave64 program run as two host waves of 32
//! can take from its own host wave, with no exchange of the halves.
//!
//! Two cases, each proved from the program, no instruction sequence taken on trust beyond what
//! is checked here:
//!
//! - **One lane elected, it loads, the value is read from the first lane.** The compiler picks
//!   one lane of the wave (`v_mbcnt` of EXEC compared with `s_ff1` of EXEC under `v_cmpx`), that
//!   lane alone computes something (loads at a wave-uniform address, arithmetic on scalars) and
//!   the wave reads it back with `v_readfirstlane`. Where EXEC holds every lane of a full
//!   console wave the console elects lane 0. Here each host wave elects its own first lane
//!   (lane 0 and lane 32 of the console wave): the `v_cmpx` compares the low five bits of the
//!   lane's number (its number in its host wave); the lane numbers themselves are unchanged.
//!   Both elected lanes compute the same values (nothing in the region depends on the lane, and
//!   the region has no side effect), so a first-lane read of them in either host wave gives
//!   what the console's lane 0 gives. Lane 32 now holds the region's values where the console's
//!   lane 32 holds the others, so every VGPR value the region leaves may only be read by a
//!   first-lane read where EXEC holds every lane (which reads lane 0 or lane 32) or inside the
//!   region; anything else keeps the form of before.
//!   Memory: the elected lane of the upper host wave loads later than the console's lane 0
//!   would, after what the lower host wave may have stored since. The two host waves of a
//!   console wave are not ordered between their meetings anywhere in this form (every load and
//!   store of the upper half already runs unordered with the lower half's), so this adds no
//!   case the form does not have; the region itself writes nothing.
//! - **A first-lane read under a guard of a value the guard's lanes hold alike.** Written in
//!   the same block under the same guard by an instruction whose vector inputs are the same in
//!   every lane (scalars, constants, such values), the value is the same in every lane of the
//!   guard, so each host wave's own first lane in the guard has the console's value. A host
//!   wave with no lane in the guard reads something else; that is right as long as only
//!   instructions under the same guard (which change nothing in such a host wave) read it.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, Structured};

thread_local! {
    /// Tests: [`find`] proves nothing on this thread.
    pub(crate) static TEST_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What [`find`] proved.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Elect {
    /// Elections (`v_cmpx` sites) taken per host wave, with the operand holding the lane's
    /// number: it is compared within the host wave (its low five bits).
    pub cmpx: HashMap<(usize, usize), usize>,
    /// First-lane reads (IR block, instruction) that read their own host wave's first lane.
    pub own_reads: HashSet<(usize, usize)>,
    /// Elections found and taken per host wave (for the log and the tests).
    pub elections: usize,
    /// Lane masks every lane has alike: compares of wave-uniform values where every lane runs,
    /// with no guard. A branch on them goes the same way in both host waves.
    pub uniform_masks: HashSet<Value>,
}

impl Elect {
    /// Whether `when` is the same in every lane: built of scalar conditions and of
    /// [`Self::uniform_masks`] only.
    pub(crate) fn uniform(&self, st: &Structured, when: Bool) -> bool {
        st.bools.support(when).iter().all(|a| match a {
            Atom::Uniform(_) => true,
            Atom::Lane(v) => self.uniform_masks.contains(v),
            _ => false,
        })
    }
}

/// Who reads a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Use {
    Inst(usize, usize),
    Phi(usize, Value),
}

/// The values `inst` (instruction `i` of block `b`) reads, less the old value of a register it
/// writes and does not compute from where no lane keeps that old value (an unguarded VALU
/// instruction, or nothing reads the lanes outside the guard: `Structured::quiet`).
fn semantic_reads(inst: &Inst, st: &Structured, b: usize, i: usize) -> Vec<Value> {
    let operands = vector_inputs(inst);
    let mut out = Vec::new();
    for &(r, v) in &inst.reads {
        if let Some(ops) = &operands
            && matches!(r, Reg::V(_))
            && inst.writes.iter().any(|w| {
                w.0 == r
                    && (st.guards[b][i].is_none() && matches!(inst.fields, Fields::Valu(_)) || st.quiet.contains(&w.1))
            })
            && !ops.contains(&v)
        {
            continue;
        }
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

fn uses(p: &Program, st: &Structured) -> HashMap<Value, Vec<Use>> {
    let mut out: HashMap<Value, Vec<Use>> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for phi in &blk.phis {
            for &a in &phi.args {
                out.entry(a).or_default().push(Use::Phi(b, phi.value));
            }
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            for v in semantic_reads(inst, st, b, i) {
                let u = out.entry(v).or_default();
                if !u.contains(&Use::Inst(b, i)) {
                    u.push(Use::Inst(b, i));
                }
            }
        }
    }
    out
}

/// The values of the VGPR operands `inst` computes from (not the old value of a register it
/// writes in lanes outside EXEC); None for an instruction this module does not look into.
fn vector_inputs(inst: &Inst) -> Option<Vec<Value>> {
    let of = |op: &Operand, out: &mut Vec<Value>| {
        if let Operand::Vector { reg, dwords } = *op {
            for k in 0..dwords.max(1) {
                if let Some(v) = inst.read(Reg::V(reg.wrapping_add(k))) {
                    out.push(v);
                }
            }
        }
    };
    let mut out = Vec::new();
    match &inst.fields {
        Fields::Valu(v) => {
            for op in &v.src {
                of(op, &mut out);
            }
            let name = inst.name();
            if name.starts_with("v_mac") || name.starts_with("v_fmac") {
                of(v.dst.as_ref()?, &mut out);
            }
        }
        Fields::Buffer { addr, .. } => of(addr, &mut out),
        Fields::Image { addr, .. } => addr.iter().for_each(|a| of(a, &mut out)),
        Fields::Flat { addr: Some(a), .. } => of(a, &mut out),
        Fields::Flat { .. } | Fields::Sop { .. } | Fields::Smem { .. } | Fields::Sopp { .. } => {}
        _ => return None,
    }
    Some(out)
}

/// Whether `inst` reads a lane mask as data through one of its scalar operands.
fn reads_mask(inst: &Inst, st: &Structured) -> bool {
    let ops: Vec<Operand> = match &inst.fields {
        Fields::Valu(v) => v.src.clone(),
        Fields::Sop { src, .. } => src.clone(),
        _ => Vec::new(),
    };
    ops.iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => [code, code + 1].iter().any(|&c| {
            c == EXEC
                || c == EXEC + 1
                || inst.read(Reg::S(c)).is_some_and(|v| st.masks.contains_key(&v) || st.highs.contains_key(&v))
        }),
        _ => false,
    })
}

/// A lane-independent instruction of an elected region: no side effect, no cross-lane step
/// (bar first-lane reads), no EXEC or mask as data, no group-shared memory.
fn plain(inst: &Inst, st: &Structured) -> bool {
    let n = inst.name();
    let bad_name = n.contains("store")
        || n.contains("atomic")
        || n.contains("cmp")
        || n.contains("lane") && n != "v_readfirstlane_b32"
        || n.contains("mbcnt")
        || n.contains("permute")
        || n.contains("saveexec")
        || n.contains("wrexec")
        || matches!(n, "s_barrier" | "s_sendmsg" | "s_sendmsghalt" | "s_setreg_b32" | "s_setreg_imm32_b32" | "s_endpgm");
    if bad_name || inst.writes.iter().any(|w| matches!(w.0, Reg::S(c) if c == EXEC || c == EXEC + 1)) {
        return false;
    }
    match &inst.fields {
        Fields::Valu(v) => v.dpp.is_none() && !reads_mask(inst, st),
        Fields::Sop { .. } => !reads_mask(inst, st),
        Fields::Smem { .. } | Fields::Sopp { .. } => true,
        Fields::Buffer { lds, .. } => (n.starts_with("buffer_load") || n.starts_with("tbuffer_load")) && !lds,
        Fields::Image { .. } => n.starts_with("image_load"),
        Fields::Flat { lds, .. } => n.starts_with("global_load") && !lds,
        _ => false,
    }
}

/// The source value of a `v_readfirstlane_b32`.
fn first_lane_source(inst: &Inst) -> Option<Value> {
    let Fields::Valu(v) = &inst.fields else { return None };
    if v.sdwa.is_some() || v.dpp.is_some() || v.abs & 1 != 0 || v.neg & 1 != 0 {
        return None;
    }
    match v.src.first() {
        Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
        _ => None,
    }
}

/// The value an instruction writes to the register of a scalar operand, read by `inst`.
fn scalar(inst: &Inst, op: Option<&Operand>) -> Option<Value> {
    match op? {
        &Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
        _ => None,
    }
}

/// The instruction writing `v`.
fn def(p: &Program) -> HashMap<Value, (usize, usize)> {
    let mut out = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                out.insert(w, (b, i));
            }
        }
    }
    out
}

/// What can be proved of `p` (a console wave64 program in two host waves of 32 that exchange):
/// `all` tells the blocks every lane runs, `uniform` the VGPR values every lane holds alike
/// (`lower::lane_uniform`), `full` that the group is whole console waves and every lane of it
/// runs (no lane left at a dispatch's count of threads).
pub(crate) fn find(p: &Program, st: &Structured, all: &[bool], uniform: &HashSet<Value>, full: bool) -> Elect {
    let mut out = Elect::default();
    if TEST_OFF.with(std::cell::Cell::get) {
        return out;
    }
    let uses = uses(p, st);
    let defs = def(p);
    let every = |b: usize| all.get(b).copied().unwrap_or(false);
    let inst = |(b, i): (usize, usize)| &p.blocks[b].insts[i];
    if full {
        for b0 in 0..p.blocks.len() {
            for found in elections(p, st, &uses, &defs, uniform, &every, b0) {
                out.cmpx.insert(found.0, found.1);
                out.own_reads.extend(found.2);
                out.elections += 1;
            }
        }
    }
    // compares every lane makes alike
    for (b, blk) in p.blocks.iter().enumerate() {
        if !every(b) {
            continue;
        }
        for (i, c) in blk.insts.iter().enumerate() {
            let Fields::Valu(v) = &c.fields else { continue };
            if !c.name().starts_with("v_cmp_") || st.guards[b][i].is_some() || v.dpp.is_some() || v.sdwa.is_some() {
                continue;
            }
            if reads_mask(c, st) || !vector_inputs(c).is_some_and(|x| x.iter().all(|y| uniform.contains(y))) {
                continue;
            }
            out.uniform_masks.extend(c.writes.iter().map(|w| w.1));
        }
    }
    // first-lane reads under a guard of what that guard's lanes hold alike
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, r) in blk.insts.iter().enumerate() {
            if r.name() != "v_readfirstlane_b32" || out.own_reads.contains(&(b, i)) {
                continue;
            }
            let Some(g) = st.guards[b][i] else { continue };
            let (Some(x), Some(&(_, dst))) = (first_lane_source(r), r.writes.first()) else { continue };
            if !alike_under(p, st, &defs, uniform, x, b, g, 8) {
                continue;
            }
            let quiet = uses.get(&dst).is_none_or(|us| {
                us.iter().all(|u| match *u {
                    Use::Inst(ub, ui) => {
                        let ri = inst((ub, ui));
                        ub == b
                            && ui > i
                            && st.guards[ub][ui] == Some(g)
                            && matches!(ri.fields, Fields::Valu(_) | Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. })
                            && plain_or_store(ri, st)
                    }
                    Use::Phi(..) => false,
                })
            });
            if quiet {
                out.own_reads.insert((b, i));
            }
        }
    }
    if std::env::var_os("VICTORY_WAVE_WHY").is_some() && (out.elections > 0 || !out.own_reads.is_empty()) {
        eprintln!("WAVE-ELECT {} elections per host wave, {} first-lane reads of the host wave's own", out.elections, out.own_reads.len());
    }
    out
}

/// [`plain`], or a vector store/atomic (a per-lane effect under its guard).
fn plain_or_store(inst: &Inst, st: &Structured) -> bool {
    plain(inst, st)
        || matches!(inst.fields, Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. })
            && (inst.name().contains("store") || inst.name().contains("atomic"))
}

/// Whether `x` is the same in every lane of guard `g` in block `b`: every lane holds it alike
/// (`uniform`), or it is written in `b` under `g` (or with no guard) from such values,
/// scalars and constants (`depth` steps back at most).
#[allow(clippy::too_many_arguments)]
fn alike_under(
    p: &Program,
    st: &Structured,
    defs: &HashMap<Value, (usize, usize)>,
    uniform: &HashSet<Value>,
    x: Value,
    b: usize,
    g: Bool,
    depth: u32,
) -> bool {
    if uniform.contains(&x) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some(&(db, di)) = defs.get(&x) else { return false };
    let d = &p.blocks[db].insts[di];
    if db != b || !matches!(st.guards[db][di], Some(h) if h == g) || !matches!(d.fields, Fields::Valu(_)) {
        return false;
    }
    if !plain(d, st) || d.name() == "v_readfirstlane_b32" {
        return false;
    }
    vector_inputs(d).is_some_and(|ins| ins.iter().all(|&y| alike_under(p, st, defs, uniform, y, b, g, depth - 1)))
}

type Found = ((usize, usize), usize, Vec<(usize, usize)>);

/// The elections in block `b0` this module can take per host wave: for each, its `v_mbcnt`
/// results and the first-lane reads that read the elected lane. The elected code is what runs
/// under the `v_cmpx`'s EXEC: instructions whose guard tests it, and, where the block ends in
/// a branch past that code (`s_cbranch_execz`), the blocks before the join.
fn elections(
    p: &Program,
    st: &Structured,
    uses: &HashMap<Value, Vec<Use>>,
    defs: &HashMap<Value, (usize, usize)>,
    uniform: &HashSet<Value>,
    every: &dyn Fn(usize) -> bool,
    b0: usize,
) -> Vec<Found> {
    let blk = &p.blocks[b0];
    if !every(b0) {
        return Vec::new();
    }
    blk.insts
        .iter()
        .enumerate()
        .filter(|(_, i)| matches!(i.name(), "v_cmpx_eq_u32" | "v_cmpx_eq_i32"))
        .filter_map(|(k, _)| election(p, st, uses, defs, uniform, every, b0, k).map_err(|why| {
            if !why.is_empty() && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!("WAVE-ELECT not taken at B{b0}.{k}: {why}");
            }
        }).ok())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn election(
    p: &Program,
    st: &Structured,
    uses: &HashMap<Value, Vec<Use>>,
    defs: &HashMap<Value, (usize, usize)>,
    uniform: &HashSet<Value>,
    every: &dyn Fn(usize) -> bool,
    b0: usize,
    k: usize,
) -> Result<Found, &'static str> {
    let blk = &p.blocks[b0];
    let cmpx = &blk.insts[k];
    let Fields::Valu(cv) = &cmpx.fields else { return Err("no VALU") };
    let at_cmpx = (b0, k);
    // the two sides: s_ff1 of a mask and v_mbcnt_hi(mask hi, v_mbcnt_lo(mask lo, 0))
    let side = |op: Option<&Operand>| -> Option<Value> {
        match *op? {
            Operand::Scalar { code, .. } if code != NULL => cmpx.read(Reg::S(code)),
            Operand::Vector { reg, .. } => cmpx.read(Reg::V(reg)),
            _ => None,
        }
    };
    let (a, c) = (side(cv.src.first()).ok_or("")?, side(cv.src.get(1)).ok_or("")?);
    let name_of = |v: Value| defs.get(&v).map(|&d| p.blocks[d.0].insts[d.1].name());
    let (first, count, n) = match (name_of(a), name_of(c)) {
        (Some("s_ff1_i32_b64"), Some("v_mbcnt_hi_u32_b32")) => (a, c, 1),
        (Some("v_mbcnt_hi_u32_b32"), Some("s_ff1_i32_b64")) => (c, a, 0),
        _ => return Err(""),
    };
    if st.guards[b0][k].is_some() {
        return Err("an election under a guard");
    }
    let at = |v: Value| defs[&v];
    let ins = |v: Value| &p.blocks[at(v).0].insts[at(v).1];
    let (ff1, hi) = (ins(first), ins(count));
    let Fields::Valu(hv) = &hi.fields else { return Err("mbcnt") };
    let low = match hv.src.get(1) {
        Some(&Operand::Vector { reg, .. }) => hi.read(Reg::V(reg)).ok_or("mbcnt")?,
        _ => return Err("mbcnt_hi over no mbcnt_lo"),
    };
    if name_of(low) != Some("v_mbcnt_lo_u32_b32") {
        return Err("mbcnt_hi over no mbcnt_lo");
    }
    let lo = ins(low);
    let Fields::Valu(lv) = &lo.fields else { return Err("mbcnt") };
    let Fields::Sop { src: fs, .. } = &ff1.fields else { return Err("ff1") };
    // one mask, every lane of a full console wave: lane 0 is elected (each host wave's lane 0)
    let mask = scalar(ff1, fs.first()).ok_or("ff1 mask")?;
    let whole = |m: Value| st.masks.get(&m) == Some(&Bool::TRUE) && defs.get(&m).is_none_or(|d| every(d.0));
    // the lane count over all lanes (-1: the lane's number) or over the same mask
    let all_ones = |v: &crate::gfx10::Valu| matches!(v.src.first(), Some(Operand::Const(193)));
    if !(all_ones(lv) && all_ones(hv)) {
        let mask_lo = scalar(lo, lv.src.first()).ok_or("a lane count over another mask")?;
        let mask_hi = scalar(hi, hv.src.first()).ok_or("a lane count over another mask")?;
        if mask != mask_lo || st.highs.get(&mask_hi) != Some(&mask) {
            return Err("a lane count over another mask");
        }
    }
    if !whole(mask) {
        return Err("a mask that may not hold every lane");
    }
    if !matches!(lv.src.get(1), Some(Operand::Const(128))) || lv.sdwa.is_some() || hv.sdwa.is_some() {
        return Err("a lane count from another base");
    }
    if [at(low), at(count), at(first)].iter().any(|d| st.guards[d.0][d.1].is_some()) {
        return Err("a lane count under a guard");
    }
    let elected: Vec<Value> = cmpx.writes.iter().map(|w| w.1).collect();
    let under = |b: usize, i: usize| {
        st.guards[b][i].is_some_and(|g| st.bools.support(g).iter().any(|a| matches!(a, Atom::Lane(v) if elected.contains(v))))
    };
    // the blocks the elected lane runs past a branch over them, to the join
    let mut region = Vec::new();
    let mut join = None;
    if k + 2 == blk.insts.len()
        && blk.insts[k + 1].name() == "s_cbranch_execz"
        && let Exit::Branch { taken, not_taken } = blk.exit
    {
        join = Some(taken);
        let mut stack = vec![not_taken];
        while let Some(b) = stack.pop() {
            if b == taken || region.contains(&b) {
                continue;
            }
            if b == b0 || region.len() >= 64 {
                return Err("a loop or a large region");
            }
            region.push(b);
            match p.blocks[b].exit {
                Exit::Jump(t) => stack.push(t),
                Exit::Branch { taken, not_taken } => stack.extend([taken, not_taken]),
                _ => return Err("a region that leaves"),
            }
        }
    }
    let inside_block = |b: usize| region.contains(&b);
    let inside = |b: usize, i: usize| inside_block(b) || under(b, i) || (b == b0 && i == k);
    // every elected instruction lane-independent: its vector values are then the same in
    // either elected lane
    let mut same: HashSet<Value> = uniform.clone();
    let mut reads = Vec::new();
    let mut written = Vec::new();
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let bl = &p.blocks[b];
        if inside_block(b) {
            if bl.preds.iter().any(|q| *q != b0 && !inside_block(*q)) {
                return Err("a region entered from elsewhere");
            }
            for phi in bl.phis.iter().filter(|phi| matches!(phi.reg, Reg::V(_))) {
                if !phi.args.iter().all(|a| same.contains(a)) {
                    return Err("a region phi of lane values");
                }
                same.insert(phi.value);
                written.push(phi.value);
            }
        }
        for (i, inst) in bl.insts.iter().enumerate() {
            if !inside(b, i) || (b == b0 && i == k) {
                continue;
            }
            if inst.name().starts_with("s_cbranch") && i + 1 == bl.insts.len() {
                if inst.name().contains("exec") || inst.name().contains("vcc") {
                    return Err("a lane branch in the region");
                }
                continue;
            }
            if !plain(inst, st) {
                return Err("an effect, a cross-lane step or a mask in the region");
            }
            if !vector_inputs(inst).is_some_and(|v| v.iter().all(|x| same.contains(x))) {
                return Err("a lane value in the region");
            }
            if inst.name() == "v_readfirstlane_b32" {
                reads.push((b, i));
            }
            for &(r, w) in &inst.writes {
                if matches!(r, Reg::V(_)) {
                    same.insert(w);
                    written.push(w);
                }
            }
        }
    }
    if reads.is_empty() && written.is_empty() {
        return Err("nothing elected");
    }
    // The elected lane's EXEC is read only where it is EXEC (in the region, by its branch).
    for &e in &elected {
        for &u in uses.get(&e).map_or(&[][..], Vec::as_slice) {
            let ok = match u {
                Use::Inst(b, i) => inside(b, i) || (b == b0 && i == k + 1),
                Use::Phi(..) => false,
            };
            if !ok {
                return Err("the elected lanes' mask read elsewhere");
            }
        }
    }
    // What differs from the console after the region: lane 32's values of what the region
    // wrote (the console's lane 32 kept others), and what is computed from them. A first-lane
    // read where EXEC is every lane reads lane 0 or 32, which hold the region's values: what
    // it gives is the console's. Anything else may compute with them (the result differs in
    // lane 32 too) but not write memory, steer lanes, make a mask or cross lanes with them.
    let mut reads_out: Vec<(usize, usize)> = Vec::new();
    let mut direct: HashSet<Value> = written.iter().copied().collect();
    if let Some(j) = join {
        for phi in p.blocks[j].phis.iter().filter(|phi| matches!(phi.reg, Reg::V(_))) {
            let from_region = p.blocks[j].preds.iter().zip(&phi.args).any(|(q, a)| inside_block(*q) && same.contains(a));
            if from_region {
                direct.insert(phi.value);
            }
        }
    }
    // (a value written under a guard from clean inputs over a differing one differs only in
    // the lanes outside that guard: Some(guard); None: it may differ in lane 32 anywhere)
    let mut tainted: HashMap<Value, Option<Bool>> = direct.iter().map(|&v| (v, None)).collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let before = tainted.clone();
        for &b in &order {
            let bl = &p.blocks[b];
            if !inside_block(b) {
                for phi in &bl.phis {
                    if phi.args.iter().any(|a| tainted.contains_key(a)) {
                        if !matches!(phi.reg, Reg::V(_)) {
                            return Err("a region value joined into a scalar");
                        }
                        tainted.insert(phi.value, None);
                    }
                }
            }
            for (i, inst) in bl.insts.iter().enumerate() {
                if inside(b, i) {
                    continue;
                }
                let guard = st.guards[b][i];
                // what this instruction sees differ: not a value that differs only outside a
                // guard this instruction's implies
                let differs = |v: &Value| match tainted.get(v) {
                    None => false,
                    Some(None) => true,
                    Some(Some(g)) => guard.is_none_or(|h| st.bools.meet(&[(h, true), (*g, false)])),
                };
                let ops = vector_inputs(inst);
                let reads = semantic_reads(inst, st, b, i);
                let kept: Vec<Value> = reads
                    .iter()
                    .copied()
                    .filter(|v| {
                        ops.as_ref().is_some_and(|o| !o.contains(v))
                            && inst.reads.iter().any(|r| r.1 == *v && matches!(r.0, Reg::V(_)) && inst.writes.iter().any(|w| w.0 == r.0))
                    })
                    .collect();
                let computed: Vec<Value> = reads.iter().copied().filter(|v| !kept.contains(v) && differs(v)).collect();
                let kept_differs = kept.iter().any(|v| tainted.contains_key(v));
                if computed.is_empty() {
                    if kept_differs {
                        // the lanes outside the guard keep a differing value
                        let t = match (guard, kept.iter().find_map(|v| tainted.get(v)).copied().flatten()) {
                            (Some(h), None) => Some(h),
                            (Some(h), Some(g)) if g == h => Some(h),
                            _ => None,
                        };
                        for w in &inst.writes {
                            if matches!(w.0, Reg::V(_)) {
                                tainted.insert(w.1, t);
                            }
                        }
                    }
                    continue;
                }
                let n = inst.name();
                if n == "v_readfirstlane_b32" {
                    let src = first_lane_source(inst);
                    if src.is_some_and(|x| direct.contains(&x)) && guard.is_none() && every(b) {
                        reads_out.push((b, i));
                        continue;
                    }
                    return Err("a first-lane read of a region value where EXEC is not every lane");
                }
                let computes = match &inst.fields {
                    Fields::Valu(v) => v.dpp.is_none() && !n.contains("lane") && !n.contains("mbcnt") && !n.contains("cmp"),
                    Fields::Buffer { lds, .. } => (n.starts_with("buffer_load") || n.starts_with("tbuffer_load")) && !lds,
                    Fields::Image { .. } => n.starts_with("image_load") || n.starts_with("image_sample"),
                    Fields::Flat { lds, .. } => n.starts_with("global_load") && !lds,
                    _ => false,
                };
                if !computes || inst.writes.iter().any(|w| !matches!(w.0, Reg::V(_))) {
                    if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                        let from: Vec<String> = computed.iter().map(|v| match defs.get(v) { Some(&(db, di)) => format!("{v:?}={}@B{db}.{di}{}", p.blocks[db].insts[di].name(), if st.guards[db][di].is_some() { "g" } else { "" }), None => format!("{v:?}=phi") }).collect();
                        eprintln!("WAVE-ELECT B{b0}.{k}: a region value reaches {n} at B{b}.{i} from {}", from.join(" "));
                    }
                    return Err("a region value reaches an effect, a mask or another lane");
                }
                for w in &inst.writes {
                    tainted.insert(w.1, None);
                }
            }
        }
        if tainted == before {
            break;
        }
    }
    reads.extend(reads_out);
    reads.sort_unstable();
    reads.dedup();
    Ok((at_cmpx, n, reads))
}
