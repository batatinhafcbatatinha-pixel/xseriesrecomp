//! `VICTORY_REMAT=1` (off unless set; read once; part of the translation, so of the shader
//! cache's key): cheap values made again where they are used, so that they do not live from
//! the block that made them to the last block that reads them.
//!
//! The console compiler interpolates a pixel program's inputs at its start (the hardware gives
//! them to the program there), and the lowering keeps that order: every `loadInput` is in the
//! entry block, and its value lives until its last reader, thousands of instructions later.
//! In a material program of the test frame some fifty such values were alive at the point of
//! most live values (162 dwords, from `tools`' liveness study of its DXIL), and the host's
//! compiler gave that program a third of the card's warps.
//!
//! What is made again: a `dx.op.loadInput` call whose operands are all constants, and a chain
//! of casts of one. Each block that reads such a value, made in another block, gets its own
//! copy at its start (after its joins); a join that takes the value from a block gets it from
//! that block's copy. The original stays for the readers in its own block, and goes when none
//! is left (`DEAD`). Reading an input is the same wherever it is read (the same element,
//! row and column; it has no effect and reads nothing that changes), so the module computes
//! the same values.
//!
//! What it costs: one interpolation per block that reads an input instead of one at the start;
//! the host's compiler may also make them one again. Measured, not assumed.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::opt::map_operands;
use super::{Module, Op, Term, V, for_each_operand};

/// Whether the pass runs.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REMAT").is_some_and(|v| v == "1"))
}

impl Module {
    /// The values a copy may be made of, by instruction: `loadInput` calls of constants, and
    /// casts of those.
    fn remat_candidates(&self) -> HashSet<u32> {
        let mut out = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (i, inst) in self.insts.iter().enumerate() {
                let i = i as u32;
                if out.contains(&i) {
                    continue;
                }
                let ok = match &inst.op {
                    Op::Call(f, args) => {
                        self.funcs.get(*f as usize).is_some_and(|f| f.name.starts_with("dx.op.loadInput"))
                            && args.iter().all(|a| matches!(a, V::Const(_)))
                    }
                    Op::Cast(_, V::Inst(j)) => out.contains(j),
                    _ => false,
                };
                if ok {
                    out.insert(i);
                    changed = true;
                }
            }
        }
        out
    }

    /// See the module's documentation. True if it made a copy.
    pub(super) fn rematerialize(&mut self) -> bool {
        let candidates = self.remat_candidates();
        if candidates.is_empty() {
            return false;
        }
        // The block each instruction is in.
        let mut home: HashMap<u32, usize> = HashMap::new();
        for (b, block) in self.blocks.iter().enumerate() {
            for &i in block.phis.iter().chain(&block.body) {
                home.insert(i, b);
            }
        }
        // Per block: the candidates read there (by its body or terminator, or by a join of a
        // successor that takes them from it) but made in another block.
        let mut wanted: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        let want = |b: usize, v: V, wanted: &mut BTreeMap<usize, Vec<u32>>| {
            if let V::Inst(j) = v
                && candidates.contains(&j)
                && home.get(&j).is_some_and(|&h| h != b)
            {
                let list = wanted.entry(b).or_default();
                if !list.contains(&j) {
                    list.push(j);
                }
            }
        };
        for (b, block) in self.blocks.iter().enumerate() {
            for &i in &block.body {
                for_each_operand(&self.insts[i as usize].op, |v| want(b, v, &mut wanted));
            }
            if let Some(Term::CondBr(c, ..)) = block.term {
                want(b, c, &mut wanted);
            }
            for &i in &block.phis {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, from) in inc {
                        want(from, v, &mut wanted);
                    }
                }
            }
        }
        if wanted.is_empty() {
            return false;
        }
        for (b, values) in wanted {
            // The copies in this block, by original; a cast's operand is the copy too.
            let mut copy: HashMap<u32, u32> = HashMap::new();
            let mut made = Vec::new();
            // Operands before their casts: a candidate's operand is a candidate made earlier.
            let mut order: Vec<u32> = Vec::new();
            fn visit(m: &Module, i: u32, cands: &HashSet<u32>, order: &mut Vec<u32>) {
                if order.contains(&i) {
                    return;
                }
                if let Op::Cast(_, V::Inst(j)) = m.insts[i as usize].op
                    && cands.contains(&j)
                {
                    visit(m, j, cands, order);
                }
                order.push(i);
            }
            for &v in &values {
                visit(self, v, &candidates, &mut order);
            }
            for i in order {
                let mut inst = self.insts[i as usize].clone();
                map_operands(&mut inst.op, |v| match v {
                    V::Inst(j) => copy.get(&j).map_or(v, |&c| V::Inst(c)),
                    _ => v,
                });
                let id = self.insts.len() as u32;
                self.insts.push(inst);
                copy.insert(i, id);
                made.push(id);
            }
            // Readers in this block take the copies.
            let block = &self.blocks[b];
            let readers: Vec<u32> = block.body.clone();
            for r in readers {
                if made.contains(&r) {
                    continue;
                }
                map_operands(&mut self.insts[r as usize].op, |v| match v {
                    V::Inst(j) => copy.get(&j).map_or(v, |&c| V::Inst(c)),
                    _ => v,
                });
            }
            if let Some(Term::CondBr(V::Inst(j), t, f)) = self.blocks[b].term
                && let Some(&c) = copy.get(&j)
            {
                self.blocks[b].term = Some(Term::CondBr(V::Inst(c), t, f));
            }
            // Joins of the successors that take the value from this block.
            let succs: Vec<usize> = super::successors(self.blocks[b].term).to_vec();
            for s in succs {
                let phis = self.blocks[s].phis.clone();
                for p in phis {
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        for (v, from) in inc.iter_mut() {
                            if *from == b
                                && let V::Inst(j) = *v
                                && let Some(&c) = copy.get(&j)
                            {
                                *v = V::Inst(c);
                            }
                        }
                    }
                }
            }
            let body = &mut self.blocks[b].body;
            let mut new_body = made;
            new_body.extend(body.iter().copied());
            *body = new_body;
        }
        true
    }
}
