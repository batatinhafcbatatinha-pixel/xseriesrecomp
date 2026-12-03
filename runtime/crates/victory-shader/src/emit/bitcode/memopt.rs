//! `VICTORY_GPU_MEM=1` (`emit::gpu_mem`), over the finished module: a read of memory
//! (`rawBufferLoad`, `bufferLoad`, `textureLoad`) that an identical read in a block that
//! dominates it already made gives that read's result, when no path from that read to this
//! one stores to memory the read could see (a buffer or texture store, an atomic, a barrier:
//! any call with an effect). Stores to group-shared memory (LDS) and the module's own arrays
//! are no such store: no view reaches them. [`super::opt`]'s `LOADS` does this within a
//! block; the lowering repeats reads in every block it opens (the host's table of strides by
//! heap slot, a descriptor's dwords, a page's directory entry) and the title reads a value
//! again after a branch.
//!
//! Exact: the same values for every input. Another thread's store that no barrier orders
//! may fall before both reads or between them; the program cannot tell which (as `LOADS`).

use std::collections::HashMap;

use super::opt::{Effect, effect, map_operands};
use super::{Module, Op, Term, V, successors};

impl Module {
    /// Returns whether any read was replaced (the dead ones are left to `DEAD`).
    pub(crate) fn reuse_reads(&mut self) -> bool {
        let n = self.blocks.len();
        if n == 0 {
            return false;
        }
        let effects: Vec<Effect> = self.funcs.iter().map(effect).collect();
        let is_read: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                effect(f) == Effect::Reads
                    && (name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad") || name.starts_with("textureLoad"))
            })
            .collect();
        // Reached blocks in reverse post-order, their predecessors and immediate dominators.
        let mut order = Vec::new();
        let mut state = vec![0u8; n];
        let mut stack = vec![(0usize, 0usize)];
        state[0] = 1;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            let succ = successors(self.blocks[b].term);
            if k < succ.len() {
                top.1 += 1;
                let s = succ[k];
                if state[s] == 0 {
                    state[s] = 1;
                    stack.push((s, 0));
                }
            } else {
                order.push(b);
                stack.pop();
            }
        }
        order.reverse();
        let mut rpo = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            rpo[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX { p } else { intersect(&idom, &rpo, p, new) };
                }
                if new != usize::MAX && idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        // Per block: the places of its stores (in its body), for the walk.
        let clobber = |m: &Module, i: u32| match &m.insts[i as usize].op {
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        };
        let stores: Vec<Vec<usize>> = (0..n)
            .map(|b| {
                self.blocks[b].body.iter().enumerate().filter(|&(_, &i)| clobber(self, i)).map(|(k, _)| k).collect()
            })
            .collect();
        let mut repl: HashMap<u32, V> = HashMap::new();
        // Reads made so far by what they read: (block, place, read).
        let mut made: HashMap<(u32, Vec<V>), Vec<(usize, usize, u32)>> = HashMap::new();
        let resolve = |repl: &HashMap<u32, V>, mut v: V| {
            while let V::Inst(i) = v {
                match repl.get(&i) {
                    Some(&r) => v = r,
                    None => break,
                }
            }
            v
        };
        for &b in &order {
            for (place, &i) in self.blocks[b].body.iter().enumerate() {
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                if !is_read[*f as usize] {
                    continue;
                }
                let key = (*f, args.iter().map(|&a| resolve(&repl, a)).collect::<Vec<_>>());
                let list = made.entry(key).or_default();
                let mut found = None;
                for &(a, at, d) in list.iter().rev() {
                    if !dominates(a, b) {
                        continue;
                    }
                    if self.clear_between(&stores, &preds, a, at, b, place) {
                        found = Some(d);
                    }
                    break;
                }
                match found {
                    Some(d) => {
                        repl.insert(i, V::Inst(d));
                    }
                    None => list.push((b, place, i)),
                }
            }
        }
        if repl.is_empty() {
            return false;
        }
        for k in 0..self.insts.len() {
            let mut op = std::mem::replace(&mut self.insts[k].op, Op::Phi(Vec::new()));
            map_operands(&mut op, |v| resolve(&repl, v));
            self.insts[k].op = op;
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }

    /// Whether no path from place `at` of block `a` to place `place` of block `b` (which `a`
    /// dominates) passes a store (`stores`: per block, the places of its stores), going from
    /// the last time it passed `a`.
    fn clear_between(&self, stores: &[Vec<usize>], preds: &[Vec<usize>], a: usize, at: usize, b: usize, place: usize) -> bool {
        if a == b && at < place {
            return !stores[a].iter().any(|&k| k > at && k < place);
        }
        if stores[a].iter().any(|&k| k > at) || stores[b].iter().any(|&k| k < place) {
            return false;
        }
        // Blocks on a way from `a` to `b` that does not pass `a` again.
        let n = self.blocks.len();
        let mut ahead = vec![false; n];
        let mut work: Vec<usize> = successors(self.blocks[a].term).to_vec();
        while let Some(x) = work.pop() {
            if x == a || ahead[x] {
                continue;
            }
            ahead[x] = true;
            work.extend(successors(self.blocks[x].term).iter().copied());
        }
        let mut behind = vec![false; n];
        let mut work: Vec<usize> = preds[b].clone();
        while let Some(x) = work.pop() {
            if x == a || behind[x] {
                continue;
            }
            behind[x] = true;
            work.extend(preds[x].iter().copied());
        }
        // (`b` itself is among them when a way from `a` comes round to it again: all of it.)
        (0..n).all(|x| !(ahead[x] && behind[x]) || stores[x].is_empty())
    }
}

/// The common dominator of `a` and `b` (by reverse post-order numbers).
fn intersect(idom: &[usize], rpo: &[usize], mut a: usize, mut b: usize) -> usize {
    while a != b {
        while rpo[a] > rpo[b] {
            a = idom[a];
        }
        while rpo[b] > rpo[a] {
            b = idom[b];
        }
    }
    a
}

#[cfg(test)]
mod tests {
    use super::super::opt::tests::{random_program, run};
    use super::super::opt::{ALL, LOADS, REUSE};

    /// Random structured programs of reads, stores, branches and loops: what they store and
    /// return is the same with the reads reused, alone and with the other passes, and reads
    /// are reused.
    #[test]
    fn reads_reused_across_blocks_leave_what_random_programs_store() {
        let mut reused = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..5u32)
                .map(|n| (0..7u32).map(|i| (seed as u32 ^ n).wrapping_mul(0x9E37_79B9).rotate_left(i * 5) ^ (i << 28) ^ n).collect())
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            for passes in [0, REUSE | LOADS, ALL] {
                let dead = super::super::opt::DEAD;
                let mut alone = random_program(seed);
                alone.optimise(passes | dead);
                let mut m = random_program(seed);
                m.optimise(passes);
                if m.reuse_reads() {
                    m.optimise(passes | dead);
                }
                reused += count(&alone).saturating_sub(count(&m));
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                m.write();
            }
        }
        eprintln!("{reused} reads reused over the random programs");
        assert!(reused > 50, "{reused} reads reused");
    }

    /// With `VICTORY_SHADER_PIPE` too: the reuse as a pass of the pipeline's rounds (after the
    /// value numbering, before dead code) leaves what random programs, guarded ones included,
    /// store; and it reuses reads there as well.
    #[test]
    fn reads_reused_inside_the_pipeline_leave_what_random_programs_store() {
        use super::super::opt::tests::random_made;
        use super::super::pipe::{PIPE, PIPE_PASSES, READS};
        let (mut with, mut without) = (0, 0);
        for seed in 1..=300u64 {
            for guarded in [false, true] {
                let plain = random_made(seed, guarded);
                let inputs: Vec<Vec<u32>> = (0..5u32)
                    .map(|n| (0..7u32).map(|i| (seed as u32 ^ n).wrapping_mul(0x9E37_79B9).rotate_left(i * 5) ^ (i << 28) ^ n).collect())
                    .collect();
                let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
                let mut pipe = random_made(seed, guarded);
                pipe.optimise(PIPE | PIPE_PASSES);
                let mut m = random_made(seed, guarded);
                m.optimise(PIPE | PIPE_PASSES | READS);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, guarded {guarded}");
                }
                without += count(&pipe);
                with += count(&m);
                m.write();
            }
        }
        eprintln!("reads left: pipeline {without}, with the reuse {with}");
        assert!(with < without, "{with} reads against {without}");
    }

    fn count(m: &super::Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(&m.insts[i as usize].op, super::Op::Call(f, _) if m.funcs[*f as usize].name.contains("bufferLoad")))
            .count()
    }
}
