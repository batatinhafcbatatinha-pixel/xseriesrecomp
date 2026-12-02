//! Counts of a module's instructions by kind (a diagnostic): what a
//! translated program costs before the driver's compiler sees it.
//!
//! `VICTORY_SHADER_CENSUS` (any value) turns the counting on; the counts of
//! the module a thread wrote last are read with [`take`]. The `translate`
//! command writes them as a table (see `apps/victory/src/translate.rs`).

use super::{Cast, Module, Op, Tag, Term, V};
use std::cell::RefCell;

/// The kinds, in the order of [`Census::counts`].
pub const KINDS: [&str; 30] = [
    "total",
    "arith",
    "math_call",
    "bitcast",
    "cast",
    "select",
    "guard_select",
    "phi",
    "extract",
    "buffer_load",
    "cbuffer_load",
    "texture_read",
    "lds_load",
    "buffer_store",
    "lds_store",
    "atomic",
    "handle",
    "annotate",
    "dimensions",
    "barrier",
    "wave_op",
    "io_other",
    "gep",
    "clamp",
    "loop_counter",
    "blocks",
    // Not a count: the longest chain of instructions each reading the one before
    // (`Module::chain_depth`).
    "depth",
    "dir_lookup",
    "load_chain",
    "load_dword1",
];

/// Instruction counts of one written module, by [`KINDS`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Census {
    pub counts: [u32; KINDS.len()],
}

thread_local! {
    /// The modules this thread wrote since the last [`take`]: the length and
    /// a hash of each one's bitcode, with its counts (a program may be
    /// emitted in several forms before one is kept).
    static WRITTEN: RefCell<Vec<(usize, u64, Census)>> = const { RefCell::new(Vec::new()) };
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Whether modules are counted (`VICTORY_SHADER_CENSUS` set).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(test) || std::env::var_os("VICTORY_SHADER_CENSUS").is_some())
}

/// The counts of the module whose bitcode the container `dxil` holds, if
/// this thread wrote it since the last call (which forgets the others).
pub fn take(dxil: &[u8]) -> Option<Census> {
    let written = WRITTEN.with(|l| std::mem::take(&mut *l.borrow_mut()));
    let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
    written
        .into_iter()
        .rev()
        .find(|(len, hash, _)| dxil.get(at..at + len).is_some_and(|b| fnv(b) == *hash))
        .map(|w| w.2)
}

/// Counts `m`, whose written form is `bitcode`, and keeps the result for
/// [`take`].
pub(crate) fn note(m: &Module, bitcode: &[u8]) {
    if !enabled() {
        return;
    }
    let c = m.census();
    WRITTEN.with(|l| l.borrow_mut().push((bitcode.len(), fnv(bitcode), c)));
}

fn kind(name: &str) -> usize {
    let n = name.strip_prefix("dx.op.").unwrap_or(name);
    let n = n.split('.').next().unwrap_or(n);
    let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
    match n {
        "unary" | "binary" | "tertiary" | "unaryBits" | "legacyF16ToF32" | "legacyF32ToF16"
        | "isSpecialFloat" | "dot2" | "dot3" | "dot4" | "quaternary" => k("math_call"),
        "bufferLoad" | "rawBufferLoad" => k("buffer_load"),
        "cbufferLoadLegacy" | "cbufferLoad" => k("cbuffer_load"),
        "bufferStore" | "rawBufferStore" | "textureStore" => k("buffer_store"),
        "atomicBinOp" | "atomicCompareExchange" => k("atomic"),
        "createHandle" | "createHandleFromBinding" | "createHandleFromHeap" => k("handle"),
        "annotateHandle" => k("annotate"),
        "getDimensions" => k("dimensions"),
        "barrier" => k("barrier"),
        _ if n.starts_with("wave") || n.starts_with("quad") => k("wave_op"),
        _ if n.starts_with("textureLoad")
            || n.starts_with("sample")
            || n.starts_with("textureGather")
            || n.starts_with("calculateLOD") =>
        {
            k("texture_read")
        }
        _ => k("io_other"),
    }
}

impl Module {
    /// The most reads of memory (buffers, constant buffers, textures; not LDS) one after
    /// another on a path of values, each read's address made from the one before (the
    /// latencies a lane waits through in a row). A loop's way round is not followed: a join
    /// takes its values from the blocks before it only.
    fn load_chain(&self, seen: &[bool], call_kind: &[usize]) -> u32 {
        let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
        let reads = [k("buffer_load"), k("cbuffer_load"), k("texture_read")];
        let mut depth: Vec<Option<u32>> = vec![None; self.insts.len()];
        let mut most = 0;
        // Blocks in reverse post-order: a value's definition before its uses, but round loops.
        let mut order = Vec::new();
        let mut state = vec![0u8; self.blocks.len()];
        let mut stack = vec![(0usize, 0usize)];
        if self.blocks.is_empty() {
            return 0;
        }
        state[0] = 1;
        while let Some(&mut (b, ref mut n)) = stack.last_mut() {
            let succ = super::successors(self.blocks[b].term);
            if *n < succ.len() {
                let s = succ[*n];
                *n += 1;
                if state[s] == 0 && seen[s] {
                    state[s] = 1;
                    stack.push((s, 0));
                }
            } else {
                order.push(b);
                stack.pop();
            }
        }
        order.reverse();
        // (with `VICTORY_CHAIN_TRACE` in tests: the operand each depth came from)
        let mut from: Vec<Option<u32>> = vec![None; self.insts.len()];
        let mut deepest = None;
        for b in order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                let mut d = 0;
                let mut op = self.insts[i as usize].op.clone();
                super::opt::map_operands(&mut op, |v| {
                    if let V::Inst(j) = v
                        && let Some(x) = depth[j as usize]
                        && (x > d || from[i as usize].is_none())
                    {
                        d = d.max(x);
                        from[i as usize] = Some(j);
                    }
                    v
                });
                if let Op::Call(f, _) = &self.insts[i as usize].op
                    && reads.contains(&call_kind[*f as usize])
                {
                    d += 1;
                }
                if d > most {
                    deepest = Some(i);
                }
                most = most.max(d);
                depth[i as usize] = Some(d);
            }
        }
        #[cfg(test)]
        if std::env::var_os("VICTORY_CHAIN_TRACE").is_some() {
            let mut at = deepest;
            let mut line = Vec::new();
            while let Some(i) = at {
                let name = match &self.insts[i as usize].op {
                    Op::Call(f, _) => self.funcs[*f as usize].name.trim_start_matches("dx.op.").to_string(),
                    Op::Bin(b, ..) => format!("{b:?}"),
                    Op::Cmp(..) => "cmp".into(),
                    Op::Select(..) => "select".into(),
                    Op::Phi(..) => "phi".into(),
                    Op::Extract(..) => "x".into(),
                    Op::Cast(..) => "cast".into(),
                    Op::Load(..) => "lds".into(),
                    _ => "?".into(),
                };
                line.push(name);
                at = from[i as usize];
            }
            line.reverse();
            eprintln!("chain {most}: {}", line.join(" "));
        }
        let _ = deepest;
        most
    }

    /// The instructions [`Module::write`] writes, by kind.
    pub(crate) fn census(&self) -> Census {
        let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
        let call_kind: Vec<usize> = self.funcs.iter().map(|f| kind(&f.name)).collect();
        let live = self.live();
        // The blocks `write` lays out: those reached from the entry.
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![0usize];
        if !self.blocks.is_empty() {
            seen[0] = true;
        }
        while let Some(b) = stack.pop() {
            for &s in super::successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        let mut c = Census::default();
        c.counts[k("load_chain")] = self.load_chain(&seen, &call_kind);
        for (b, blk) in self.blocks.iter().enumerate() {
            if !seen[b] {
                continue;
            }
            c.counts[k("blocks")] += 1;
            let _: Option<Term> = blk.term;
            for &i in blk
                .phis
                .iter()
                .filter(|&&i| live[i as usize])
                .chain(&blk.body)
            {
                c.counts[0] += 1;
                let at = match &self.insts[i as usize].op {
                    Op::Bin(..) | Op::Cmp(..) => k("arith"),
                    Op::Cast(Cast::Bitcast, _) => k("bitcast"),
                    Op::Cast(..) => k("cast"),
                    Op::Select(..) => k("select"),
                    Op::Extract(..) => k("extract"),
                    Op::Phi(_) => k("phi"),
                    Op::Gep(..) => k("gep"),
                    Op::Load(_) => k("lds_load"),
                    Op::Store(..) => k("lds_store"),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => k("atomic"),
                    Op::Call(f, _) => call_kind[*f as usize],
                };
                c.counts[at] += 1;
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name.contains("rawBufferLoad")
                    // (the call's operands: the opcode, the handle, two places, the mask, ...)
                    && args.get(4).and_then(|&m| self.int_k(m)).is_some_and(|k| k.1 == 1)
                {
                    c.counts[k("load_dword1")] += 1;
                }
                match self.tags.get(&i) {
                    Some(Tag::Guard) => c.counts[k("guard_select")] += 1,
                    Some(Tag::Clamp) => c.counts[k("clamp")] += 1,
                    Some(Tag::Counter) => c.counts[k("loop_counter")] += 1,
                    Some(Tag::Directory) => c.counts[k("dir_lookup")] += 1,
                    None => {}
                }
                let _ = V::Inst(i);
            }
        }
        c.counts[k("depth")] = self.chain_depth();
        c
    }
}
