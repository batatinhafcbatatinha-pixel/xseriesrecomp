//! The semantic IR: one function in SSA form as ONE LANE runs it.
//!
//! * Values are typed ([`Ty`]): booleans, integers and floats with a width, and vectors of
//!   those, kept apart from scalars. A register dword of the console is no type here: a
//!   float stays a float from the operation that makes it to the one that reads it, and
//!   [`Op::Bits`]/[`Op::Float`] mark the places where the code really reinterprets.
//! * An operation of the console that a target has no equal for stays ONE node until code
//!   generation ([`Op::LegacyMul`], [`Op::FMin`], [`Op::Shl`] with the console's count,
//!   [`Op::Mul24`], [`Op::Bfe`], [`Op::RawLoad`] with its addressing form, [`Op::Wave`]).
//!   The analyses see the operation, not its emulation, and a rule that proves the plain
//!   form equal replaces the node ([`crate::rules`]).
//! * Whether a value is the same in every lane of a wave is not a type but a fact the
//!   uniformity analysis derives ([`crate::analysis::Rate`]).

use std::fmt;

/// An SSA value: the index of the instruction that defines it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Val(pub u32);

pub type BlockId = usize;

/// A scalar type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Scalar {
    Bool,
    /// Bits: 32 or 64.
    Int(u8),
    /// Bits: 16, 32 or 64.
    Float(u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ty {
    Void,
    S(Scalar),
    /// A vector of 2 to 4 scalars (a texel, a typed buffer element).
    V(u8, Scalar),
    /// A resource of the view heap.
    Handle,
}

pub const BOOL: Ty = Ty::S(Scalar::Bool);
pub const I32: Ty = Ty::S(Scalar::Int(32));
pub const F32: Ty = Ty::S(Scalar::Float(32));

/// Integer compares (of 32-bit values).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IPred {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

/// Float compares: `ordered` ones are false when an operand is no number, the others true.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FPred {
    pub lt: bool,
    pub eq: bool,
    pub gt: bool,
    pub unordered: bool,
}

/// What the hardware hands a compute lane.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Input {
    /// A dword of the user data (root constants and table offsets), by its index in the
    /// host's user-data buffer.
    UserData(u32),
    /// The thread's number in its group, per axis.
    ThreadId(u8),
    /// The group's number, per axis.
    GroupId(u8),
}

/// How a raw buffer access names its dword.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Addressing {
    /// `args[1]` is the byte offset.
    Offset,
    /// `args[1]` is the element index, `args[2]` the byte offset in the element; the stride
    /// is the view's.
    Indexed,
}

/// A whole-wave operation over the lanes that reach it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Wave {
    /// Some lane's boolean is set.
    Any,
    /// Every lane's is.
    All,
    /// How many are.
    Count,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Op {
    /// By type: 0/1, the integer, the float's bits.
    Const(u64),
    /// A register the program reads before it writes it: any value will do.
    Undef,
    /// What this translator cannot express (the reason); fatal only if it is still live
    /// after dead code is gone.
    Poison(&'static str),
    /// Survey only ([`crate::lift::survey`]): the result (or, with `effect`, the doing) of
    /// an instruction this translator has no rule for. `args`: what it reads. No backend
    /// emits it; it keeps the rest of the function analysable.
    /// `cross`: it may read other lanes (or works on the wave as a whole), so its operands
    /// count in every lane; otherwise only in the lanes that run it.
    Unknown { what: &'static str, effect: bool, cross: bool },
    Input(Input),
    Phi,

    // Integers, 32 bits, wrapping.
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Not,
    /// Shifts as the console has them: the count is taken modulo 32.
    Shl,
    LShr,
    AShr,
    /// The same with a count proven below 32 ([`crate::rules`]): the target's own shift.
    ShlPlain,
    LShrPlain,
    AShrPlain,
    /// The high 32 bits of the 64-bit product.
    MulHi { signed: bool },
    /// The low 32 bits of the product of the operands' low 24 bits (sign-extended when
    /// `signed`).
    Mul24 { signed: bool },
    UMin,
    UMax,
    SMin,
    SMax,
    /// `args`: value, first bit, count; bits past 31 and counts past 31 as the console.
    Bfe { signed: bool },
    BitRev,
    CountBits,
    /// Index of the lowest set bit, -1 for 0.
    FindLsb,

    // Floats.
    FAdd,
    FSub,
    FMul,
    /// `0 × anything = 0` (also an infinity or no number).
    LegacyMul,
    /// Fused: one rounding.
    Fma,
    /// The number of a number and no number; of zeros, the negative one for min and the
    /// positive one for max.
    FMin,
    FMax,
    /// The target's own min/max, where [`crate::rules`] proved the zeros cannot differ.
    FMinPlain,
    FMaxPlain,
    FNeg,
    FAbs,
    /// To 0..1; no number becomes 0.
    Saturate,
    Rcp,
    Rsq,
    Sqrt,
    Floor,
    Ceil,
    Trunc,
    RoundEven,
    Exp2,
    Log2,

    // Conversions.
    UToF,
    SToF,
    /// Saturating; no number becomes 0 (the host's conversion does the same).
    FToU,
    FToS,
    /// A float's bits as an integer of its width, and back.
    Bits,
    Float,
    /// A boolean as 0 or 1.
    ZExt,

    ICmp(IPred),
    FCmp(FPred),
    /// `args`: condition, value if set, value if clear.
    Select,

    /// `args`: a boolean per lane. The result is the same in every lane.
    Wave(Wave),

    /// A raw buffer of the view heap: `args[0]` is the heap index.
    Buffer { writable: bool },
    /// `args`: handle, then as [`Addressing`] says. One dword.
    RawLoad(Addressing),
    /// `args`: handle, address as [`Addressing`] says, value, then the lanes that store
    /// (a boolean).
    RawStore(Addressing),
}

#[derive(Clone, Debug)]
pub struct Inst {
    pub op: Op,
    pub ty: Ty,
    pub args: Vec<Val>,
    pub block: BlockId,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Term {
    Jump(BlockId),
    Branch { cond: Val, taken: BlockId, not_taken: BlockId },
    Return,
}

#[derive(Clone, Debug)]
pub struct Block {
    /// In order; phis first.
    pub insts: Vec<Val>,
    pub preds: Vec<BlockId>,
    pub term: Term,
}

#[derive(Clone, Debug, Default)]
pub struct Func {
    pub insts: Vec<Inst>,
    /// Block 0 is the entry; the order is a reverse postorder.
    pub blocks: Vec<Block>,
    /// Thread-group size.
    pub threads: [u32; 3],
    /// User-data dwords read: index, and the root parameter slot and dword it is.
    pub user_data: Vec<victory_shader::emit::UserData>,
    /// Per instruction: the byte offset of the machine instruction it was lifted from
    /// (`u32::MAX`: none), for reports.
    pub origin: Vec<u32>,
    /// The offset new instructions get.
    pub at: u32,
    /// Guarded VGPR writes: the `select(guard, new, old)`, the machine offset and the VGPR.
    pub guard_writes: Vec<(Val, u32, u8)>,
    /// Vector writes no guard is left on (every lane that reaches them runs them): the
    /// value written, its block, the machine offset and the VGPR.
    pub plain_writes: Vec<(Val, BlockId, u32, u8)>,
    /// The lane guard of an [`Op::Unknown`] with an effect, where it has one.
    pub unknown_guards: std::collections::HashMap<Val, Val>,
}

impl Op {
    /// Whether dropping an unused instance changes what the program does.
    pub fn has_effect(&self) -> bool {
        matches!(self, Op::RawStore(_) | Op::Unknown { effect: true, .. })
    }

    /// Whether two instances with equal arguments are one value.
    pub fn is_pure(&self) -> bool {
        !matches!(
            self,
            Op::RawStore(_) | Op::RawLoad(_) | Op::Phi | Op::Wave(_) | Op::Undef | Op::Poison(_) | Op::Unknown { .. }
        )
    }
}

impl Func {
    /// A new instruction in no block's list (a leaf, or one the caller places).
    pub fn raw(&mut self, inst: Inst) -> Val {
        let v = Val(self.insts.len() as u32);
        self.origin.resize(self.insts.len(), u32::MAX);
        self.origin.push(if inst.block == usize::MAX { u32::MAX } else { self.at });
        self.insts.push(inst);
        v
    }

    pub fn add(&mut self, block: BlockId, op: Op, ty: Ty, args: Vec<Val>) -> Val {
        let v = self.raw(Inst { op, ty, args, block });
        self.blocks[block].insts.push(v);
        v
    }

    /// Whether `v` depends on a join (a phi) within `limit` operations.
    pub fn through_join(&self, v: Val, limit: usize) -> bool {
        let (mut seen, mut work) = (std::collections::HashSet::new(), vec![v]);
        while let Some(x) = work.pop() {
            if !seen.insert(x) || seen.len() > limit {
                continue;
            }
            if self.inst(x).op == Op::Phi {
                return true;
            }
            work.extend(self.inst(x).args.iter().copied());
        }
        false
    }

    /// A phi goes before the block's other instructions.
    pub fn add_phi(&mut self, block: BlockId, ty: Ty) -> Val {
        let v = self.raw(Inst { op: Op::Phi, ty, args: Vec::new(), block });
        let at = self.blocks[block].insts.iter().take_while(|&&i| self.insts[i.0 as usize].op == Op::Phi).count();
        self.blocks[block].insts.insert(at, v);
        v
    }

    pub fn inst(&self, v: Val) -> &Inst {
        &self.insts[v.0 as usize]
    }

    pub fn ty(&self, v: Val) -> Ty {
        self.insts[v.0 as usize].ty
    }

    pub fn const_of(&self, v: Val) -> Option<u64> {
        match self.inst(v).op {
            Op::Const(k) => Some(k),
            _ => None,
        }
    }

    pub fn successors(&self, b: BlockId) -> Vec<BlockId> {
        match self.blocks[b].term {
            Term::Jump(t) => vec![t],
            Term::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            Term::Return => vec![],
        }
    }

    /// Instructions in the blocks, phis included.
    pub fn live_count(&self) -> usize {
        self.blocks.iter().map(|b| b.insts.len()).sum()
    }

    /// Immediate dominators (block 0 its own), over the reverse postorder the blocks are in.
    pub fn idoms(&self) -> Vec<BlockId> {
        let n = self.blocks.len();
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..n {
                let mut new = usize::MAX;
                for &p in &self.blocks[b].preds {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while x > y {
                                x = idom[x];
                            }
                            while y > x {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        idom
    }
}

impl fmt::Display for Func {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (n, b) in self.blocks.iter().enumerate() {
            writeln!(f, "b{n}: preds {:?}", b.preds)?;
            for &v in &b.insts {
                let i = self.inst(v);
                let args: Vec<String> = i.args.iter().map(|a| format!("%{}", a.0)).collect();
                writeln!(f, "  %{} = {:?} {:?} {}", v.0, i.ty, i.op, args.join(", "))?;
            }
            writeln!(f, "  {:?}", b.term)?;
        }
        Ok(())
    }
}
