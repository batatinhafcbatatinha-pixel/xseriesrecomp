//! `VICTORY_SHADER_PROVEN=1`: vector writes that keep no old value, by proof over the whole
//! program (wave 11, front 2).
//!
//! A vector instruction writes only the lanes of EXEC; the others keep what the register
//! held. Where the lowering cannot leave that to control flow it emits
//! `select(lane runs, new, old)`: always in the forms that keep a wave's lanes together (a
//! console wave of 64 run as two host waves, a branch the wave takes as one), where every
//! lane walks every block. The select is needed only if some lane that did NOT run the
//! write later reads the register expecting the old value. In the program as one lane runs
//! it ([`crate::structure`]) and in SSA form ([`crate::ir`]) that has an exact shape: such
//! a lane reads the register through a JOIN (a phi) of the written value with another one,
//! or it left a loop the write is in and reads after it.
//!
//! So a write of value `n` in block `B` under the lane guard `g` (none: every lane that
//! reaches `B` runs it) keeps no old value when every reader of `n`
//!
//! * is no join that something reads (the lanes that came another way need the old value:
//!   this is the select that is really necessary),
//! * is in the innermost loop `B` is in (a lane that left the loop earlier would see the
//!   value of a later turn),
//! * reads only its own lane (no DPP, lane read or write, permute: those read lanes that
//!   did not run the write),
//! * and, if the write is guarded, runs only in lanes of the guard: its own guard implies
//!   `g`, or what holds in every lane entering its block does.
//!
//! Why this suffices: a reader other than a join is dominated by `B`, so within one turn of
//! the loop every lane that runs it ran through `B` first, and with the last point was in
//! `g`. No lane outside the write's lanes reads `n`, in whatever form the program is
//! lowered: the lanes a wave-wide form drags through a block they did not take run its
//! instructions under their own EXEC bit, which is clear, so they write and store nothing.
//!
//! The facts are computed on the lane form and handed to the lowering by machine offset and
//! register ([`super::lower::Hints::quiet`]), so every form of the same program can use
//! them. A program the analysis cannot take (its lane form is refused) gets no hints: it is
//! translated as without the switch.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::structure::Structured;

/// Whether the switch is on. Part of the translation: the shader cache keys on it while it
/// is on (`victory-gpu`'s does).
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_PROVEN").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's setting of the switch, for its thread only.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Why a vector write keeps its old value, or that it need not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// No lane outside the write's reads the result.
    Quiet,
    /// A join of the value with another one is read: necessary.
    Join,
    /// Read outside the loop the write is in: necessary where lanes leave at different turns.
    LoopExit,
    /// Read by an instruction that reads other lanes.
    CrossLane,
    /// Read where the write's guard is not known to hold.
    Guard,
}

/// The verdicts of a program's vector writes, counted, and the quiet ones.
#[derive(Debug, Clone, Default)]
pub struct Proven {
    /// (machine offset, VGPR) of the writes that keep no old value.
    pub quiet: HashSet<(usize, u8)>,
    /// Sites by verdict: quiet, join, loop exit, cross-lane, guard.
    pub counts: [usize; 5],
}

/// Whether `inst` may read another lane's registers, or the register file by a computed
/// index.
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
        }
        Fields::Buffer { .. } | Fields::Flat { .. } | Fields::Image { .. } => false,
        Fields::Ds { gds, .. } => *gds || n.contains("permute") || n.contains("swizzle"),
        _ => true,
    }
}

/// Whether `inst`, which writes VGPR `reg`, also reads it as an operand (not only as the
/// value the lanes it does not run keep).
fn reads_as_operand(inst: &Inst, reg: u8) -> bool {
    let names = |o: &Operand| matches!(*o, Operand::Vector { reg: r, dwords } if (r..r.saturating_add(dwords.max(1))).contains(&reg));
    let n = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.src.iter().any(names)
                || v.sdwa.is_some()
                || v.opsel != 0
                || v.opsel_hi != 0
                // Accumulators, swaps, and the 16-bit forms that keep the other half.
                || ["v_fmac", "v_mac", "v_dot", "v_swap", "16", "v_pk_", "v_fma_mix"].iter().any(|w| n.contains(w))
        }
        // A load's data registers are its destination; anything else reads what it names.
        _ => !["load", "sample", "gather", "get_", "read", "bvh"].iter().any(|w| n.contains(w)),
    }
}

enum Reader {
    Inst(usize, usize),
    Phi(usize, usize),
}

/// The analysis of `p` with its lane form `st` ([`crate::structure::structure`]).
pub fn analyse(p: &Program, st: &Structured) -> Proven {
    let n = p.blocks.len();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        rpo[b] = k;
    }
    // Innermost loop of each block: the smallest natural loop body it is in.
    let mut bodies: Vec<Vec<bool>> = Vec::new();
    let mut headers: Vec<usize> = Vec::new();
    for &b in &order {
        for &h in &p.blocks[b].exit.successors() {
            if rpo[h] == usize::MAX || rpo[h] > rpo[b] {
                continue;
            }
            let mut body = vec![false; n];
            body[h] = true;
            let mut work = vec![b];
            while let Some(x) = work.pop() {
                if std::mem::replace(&mut body[x], true) {
                    continue;
                }
                work.extend(p.blocks[x].preds.iter().copied().filter(|&q| rpo[q] != usize::MAX));
            }
            // (two back edges to one header: one loop)
            match headers.iter().position(|&o| o == h) {
                Some(l) => bodies[l].iter_mut().zip(&body).for_each(|(a, b)| *a |= *b),
                None => {
                    headers.push(h);
                    bodies.push(body);
                }
            }
        }
    }
    let sizes: Vec<usize> = bodies.iter().map(|b| b.iter().filter(|x| **x).count()).collect();
    let innermost: Vec<Option<usize>> = (0..n)
        .map(|b| (0..bodies.len()).filter(|&l| bodies[l][b]).min_by_key(|&l| sizes[l]))
        .collect();
    // Readers of each value. An instruction that overwrites a register in every lane that
    // reaches it does not read the old value (the lanes that did not reach it read it
    // through a join, if at all).
    let mut readers: HashMap<Value, Vec<Reader>> = HashMap::new();
    for &b in &order {
        for (k, phi) in p.blocks[b].phis.iter().enumerate() {
            for &a in &phi.args {
                readers.entry(a).or_default().push(Reader::Phi(b, k));
            }
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            for &(reg, v) in &inst.reads {
                if let Reg::V(r) = reg
                    && inst.write(reg).is_some()
                    && st.guards[b][i].is_none()
                    && !crosses_lanes(inst)
                    && !reads_as_operand(inst, r)
                {
                    continue;
                }
                readers.entry(v).or_default().push(Reader::Inst(b, i));
            }
        }
    }
    // Joins something reads: by an instruction, or by another such join.
    let mut live: HashSet<Value> = HashSet::new();
    let mut work: Vec<Value> = Vec::new();
    for &b in &order {
        for phi in &p.blocks[b].phis {
            if readers.get(&phi.value).is_some_and(|rs| rs.iter().any(|r| matches!(r, Reader::Inst(..)))) {
                work.push(phi.value);
            }
        }
    }
    let phi_of: HashMap<Value, (usize, usize)> = order
        .iter()
        .flat_map(|&b| p.blocks[b].phis.iter().enumerate().map(move |(k, phi)| (phi.value, (b, k))))
        .collect();
    while let Some(v) = work.pop() {
        if !live.insert(v) {
            continue;
        }
        let (b, k) = phi_of[&v];
        work.extend(p.blocks[b].phis[k].args.iter().copied().filter(|a| phi_of.contains_key(a)));
    }
    let mut bools = st.bools.clone();
    let mut implied: HashMap<(crate::structure::Bool, crate::structure::Bool), bool> = HashMap::new();
    let mut implies = |a, b| *implied.entry((a, b)).or_insert_with(|| bools.implies(a, b));
    let mut out = Proven::default();
    // Per (offset, register): every write there must be quiet (a block may be copied).
    let mut sites: HashMap<(usize, u8), Verdict> = HashMap::new();
    for &b in &order {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            for &(reg, value) in &inst.writes {
                let Reg::V(r) = reg else { continue };
                let guard = st.guards[b][i];
                let mut verdict = if crosses_lanes(inst) { Verdict::CrossLane } else { Verdict::Quiet };
                for reader in readers.get(&value).map_or(&[][..], |r| r) {
                    if verdict != Verdict::Quiet {
                        break;
                    }
                    verdict = match *reader {
                        Reader::Phi(pb, k) => {
                            let phi = &p.blocks[pb].phis[k];
                            if live.contains(&phi.value) && phi.args.iter().any(|&a| a != value) {
                                Verdict::Join
                            } else {
                                Verdict::Quiet
                            }
                        }
                        Reader::Inst(x, j) => {
                            let reader = &p.blocks[x].insts[j];
                            if crosses_lanes(reader) {
                                Verdict::CrossLane
                            } else if innermost[b].is_some_and(|l| !bodies[l][x]) {
                                Verdict::LoopExit
                            } else if let Some(g) = guard {
                                // The lanes of the reader that see `value`: those it runs
                                // in, and, where it keeps the register, all that reach it.
                                let keeps = reader.write(reg).is_some();
                                let own = st.guards[x][j].filter(|_| !keeps);
                                if own.is_some_and(|h| implies(h, g)) || implies(st.reach[x], g) {
                                    Verdict::Quiet
                                } else {
                                    Verdict::Guard
                                }
                            } else {
                                Verdict::Quiet
                            }
                        }
                    };
                }
                let site = sites.entry((inst.machine.offset, r)).or_insert(verdict);
                if *site == Verdict::Quiet {
                    *site = verdict;
                }
            }
        }
    }
    for (site, verdict) in sites {
        out.counts[verdict as usize] += 1;
        if verdict == Verdict::Quiet {
            out.quiet.insert(site);
        }
    }
    out
}
