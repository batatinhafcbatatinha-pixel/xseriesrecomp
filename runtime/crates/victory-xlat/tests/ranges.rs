//! The analyses must over-approximate: whatever a lane computes lies inside the range the
//! analysis gave the value. Checked on random functions (straight-line code, joins and a
//! loop) run by the reference execution on inputs full of special values.

use victory_xlat::analysis::analyse;
use victory_xlat::interp::{self, Env};
use victory_xlat::sir::{BOOL, Block, F32, FPred, Func, I32, IPred, Input, Inst, Op, Term, Ty, Val};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const SPECIAL: [u32; 20] = [
    0, 0x8000_0000, 0x3F80_0000, 0xBF80_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0001, 1, 0x0080_0000, 0x7F7F_FFFF, 0xFF7F_FFFF,
    0x4F00_0000, 0x3400_0000, 31, 32, 0xFFFF_FFFF, 0x00FF_FFFF, 0x0100_0000, 0x3F00_0000,
];

fn leaf(f: &mut Func, op: Op, ty: Ty) -> Val {
    f.raw(Inst { op, ty, args: Vec::new(), block: usize::MAX })
}

/// Appends `n` random operations to `block`, over the values in `ints`, `floats`, `bools`.
fn fill(f: &mut Func, r: &mut Rng, block: usize, n: usize, ints: &mut Vec<Val>, floats: &mut Vec<Val>, bools: &mut Vec<Val>) {
    for _ in 0..n {
        let i = |r: &mut Rng, ints: &Vec<Val>| ints[r.below(ints.len())];
        let fl = |r: &mut Rng, floats: &Vec<Val>| floats[r.below(floats.len())];
        match r.below(46) {
            0 => ints.push(f.add(block, Op::Add, I32, vec![i(r, ints), i(r, ints)])),
            1 => ints.push(f.add(block, Op::Sub, I32, vec![i(r, ints), i(r, ints)])),
            2 => ints.push(f.add(block, Op::Mul, I32, vec![i(r, ints), i(r, ints)])),
            3 => ints.push(f.add(block, Op::And, I32, vec![i(r, ints), i(r, ints)])),
            4 => ints.push(f.add(block, Op::Or, I32, vec![i(r, ints), i(r, ints)])),
            5 => ints.push(f.add(block, Op::Xor, I32, vec![i(r, ints), i(r, ints)])),
            6 => ints.push(f.add(block, Op::Shl, I32, vec![i(r, ints), i(r, ints)])),
            7 => ints.push(f.add(block, Op::LShr, I32, vec![i(r, ints), i(r, ints)])),
            8 => ints.push(f.add(block, Op::AShr, I32, vec![i(r, ints), i(r, ints)])),
            9 => ints.push(f.add(block, Op::MulHi { signed: false }, I32, vec![i(r, ints), i(r, ints)])),
            10 => ints.push(f.add(block, Op::Mul24 { signed: false }, I32, vec![i(r, ints), i(r, ints)])),
            11 => ints.push(f.add(block, Op::UMin, I32, vec![i(r, ints), i(r, ints)])),
            12 => ints.push(f.add(block, Op::UMax, I32, vec![i(r, ints), i(r, ints)])),
            13 => ints.push(f.add(block, Op::Bfe { signed: false }, I32, vec![i(r, ints), i(r, ints), i(r, ints)])),
            14 => ints.push(f.add(block, Op::CountBits, I32, vec![i(r, ints)])),
            15 => ints.push(f.add(block, Op::ZExt, I32, vec![bools[r.below(bools.len())]])),
            16 => ints.push(f.add(block, Op::FToU, I32, vec![fl(r, floats)])),
            17 => ints.push(f.add(block, Op::Select, I32, vec![bools[r.below(bools.len())], i(r, ints), i(r, ints)])),
            18 => ints.push(f.add(block, Op::Bits, I32, vec![fl(r, floats)])),
            19 => floats.push(f.add(block, Op::Float, F32, vec![i(r, ints)])),
            20 => floats.push(f.add(block, Op::UToF, F32, vec![i(r, ints)])),
            21 => floats.push(f.add(block, Op::SToF, F32, vec![i(r, ints)])),
            22 | 23 => floats.push(f.add(block, Op::FAdd, F32, vec![fl(r, floats), fl(r, floats)])),
            24 => floats.push(f.add(block, Op::FSub, F32, vec![fl(r, floats), fl(r, floats)])),
            25 | 26 => floats.push(f.add(block, Op::FMul, F32, vec![fl(r, floats), fl(r, floats)])),
            27 | 28 => floats.push(f.add(block, Op::LegacyMul, F32, vec![fl(r, floats), fl(r, floats)])),
            29 => floats.push(f.add(block, Op::Fma, F32, vec![fl(r, floats), fl(r, floats), fl(r, floats)])),
            30 => floats.push(f.add(block, Op::FMin, F32, vec![fl(r, floats), fl(r, floats)])),
            31 => floats.push(f.add(block, Op::FMax, F32, vec![fl(r, floats), fl(r, floats)])),
            32 => floats.push(f.add(block, Op::FNeg, F32, vec![fl(r, floats)])),
            33 => floats.push(f.add(block, Op::FAbs, F32, vec![fl(r, floats)])),
            34 | 35 => floats.push(f.add(block, Op::Saturate, F32, vec![fl(r, floats)])),
            36 => floats.push(f.add(block, Op::Rcp, F32, vec![fl(r, floats)])),
            37 => floats.push(f.add(block, Op::Sqrt, F32, vec![fl(r, floats)])),
            38 => floats.push(f.add(block, Op::Floor, F32, vec![fl(r, floats)])),
            39 => floats.push(f.add(block, Op::Ceil, F32, vec![fl(r, floats)])),
            40 => floats.push(f.add(block, Op::Trunc, F32, vec![fl(r, floats)])),
            41 => floats.push(f.add(block, Op::RoundEven, F32, vec![fl(r, floats)])),
            42 => floats.push(f.add(block, Op::Select, F32, vec![bools[r.below(bools.len())], fl(r, floats), fl(r, floats)])),
            43 => {
                let p = [IPred::Eq, IPred::Ult, IPred::Sgt, IPred::Ne][r.below(4)];
                bools.push(f.add(block, Op::ICmp(p), BOOL, vec![i(r, ints), i(r, ints)]));
            }
            44 => {
                let p = FPred { lt: r.below(2) == 0, eq: r.below(2) == 0, gt: r.below(2) == 0, unordered: r.below(2) == 0 };
                bools.push(f.add(block, Op::FCmp(p), BOOL, vec![fl(r, floats), fl(r, floats)]));
            }
            _ => floats.push(f.add(block, Op::Exp2, F32, vec![fl(r, floats)])),
        }
    }
}

/// b0 -> (b1 | b2) -> b3 (joins) -> b4 loop (a counter and two carried values) -> b5.
fn random(r: &mut Rng) -> Func {
    let block = |preds: Vec<usize>| Block { insts: Vec::new(), preds, term: Term::Return };
    let mut f = Func { threads: [8, 1, 1], ..Func::default() };
    f.blocks = vec![block(vec![]), block(vec![0]), block(vec![0]), block(vec![1, 2]), block(vec![3, 4]), block(vec![4])];
    let mut ints = Vec::new();
    for k in 0..4 {
        ints.push(leaf(&mut f, Op::Input(Input::UserData(k)), I32));
    }
    ints.push(leaf(&mut f, Op::Input(Input::ThreadId(0)), I32));
    for _ in 0..4 {
        let k = SPECIAL[r.below(SPECIAL.len())];
        ints.push(leaf(&mut f, Op::Const(u64::from(k)), I32));
    }
    let mut floats = Vec::new();
    for _ in 0..4 {
        let k = SPECIAL[r.below(SPECIAL.len())];
        floats.push(leaf(&mut f, Op::Const(u64::from(k)), F32));
    }
    floats.push(f.add(0, Op::Float, F32, vec![ints[0]]));
    floats.push(f.add(0, Op::Float, F32, vec![ints[1]]));
    let mut bools = vec![leaf(&mut f, Op::Const(1), BOOL)];
    fill(&mut f, r, 0, 12, &mut ints, &mut floats, &mut bools);
    let cond = f.add(0, Op::ICmp(IPred::Ult), BOOL, vec![ints[2], ints[3]]);
    f.blocks[0].term = Term::Branch { cond, taken: 1, not_taken: 2 };
    // Each arm computes a float and an integer of its own; b3 joins them.
    let mut arms = Vec::new();
    for b in [1, 2] {
        let (mut i2, mut f2, mut b2) = (ints.clone(), floats.clone(), bools.clone());
        fill(&mut f, r, b, 8, &mut i2, &mut f2, &mut b2);
        arms.push((*i2.last().unwrap(), *f2.last().unwrap()));
        f.blocks[b].term = Term::Jump(3);
    }
    let pi = f.add_phi(3, I32);
    f.insts[pi.0 as usize].args = vec![arms[0].0, arms[1].0];
    let pf = f.add_phi(3, F32);
    f.insts[pf.0 as usize].args = vec![arms[0].1, arms[1].1];
    ints.push(pi);
    floats.push(pf);
    fill(&mut f, r, 3, 8, &mut ints, &mut floats, &mut bools);
    f.blocks[3].term = Term::Jump(4);
    // The loop: n from 0 to at most 5, x and y carried.
    let (n, x, y) = (f.add_phi(4, I32), f.add_phi(4, F32), f.add_phi(4, I32));
    let (zero, one, five) = (leaf(&mut f, Op::Const(0), I32), leaf(&mut f, Op::Const(1), I32), leaf(&mut f, Op::Const(5), I32));
    let (x0, y0) = (*floats.last().unwrap(), *ints.last().unwrap());
    ints.extend([n, y]);
    floats.push(x);
    fill(&mut f, r, 4, 10, &mut ints, &mut floats, &mut bools);
    let n1 = f.add(4, Op::Add, I32, vec![n, one]);
    let (x1, y1) = (*floats.last().unwrap(), *ints.last().unwrap());
    f.insts[n.0 as usize].args = vec![zero, n1];
    f.insts[x.0 as usize].args = vec![x0, x1];
    f.insts[y.0 as usize].args = vec![y0, y1];
    let again = f.add(4, Op::ICmp(IPred::Ult), BOOL, vec![n1, five]);
    f.blocks[4].term = Term::Branch { cond: again, taken: 4, not_taken: 5 };
    fill(&mut f, r, 5, 6, &mut ints, &mut floats, &mut bools);
    f
}

#[test]
fn every_value_a_lane_computes_is_inside_its_range() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut checked, mut narrow) = (0u64, 0u64);
    for round in 0..400 {
        let f = random(&mut r);
        let facts = analyse(&f);
        for _ in 0..40 {
            let ud: Vec<u32> = (0..4).map(|_| if r.below(3) == 0 { r.next() as u32 } else { SPECIAL[r.below(SPECIAL.len())] }).collect();
            let mut env = Env { user_data: ud.clone(), thread: [r.below(8) as u32, 0, 0], ..Env::default() };
            let mut bad = None;
            let result = interp::trace(&f, &mut env, &mut |v, x| {
                checked += 1;
                let ty = f.ty(v);
                if ty == I32 {
                    let range = facts.int(v);
                    narrow += u64::from(range != victory_xlat::analysis::IRange::FULL);
                    if (x as u32) < range.lo || (x as u32) > range.hi {
                        bad = Some(format!("%{} = {:#x} outside {range:?}", v.0, x));
                    }
                }
                // (an integer's float range is of its bits read as a float)
                if ty == F32 || ty == I32 {
                    let range = facts.float(v);
                    narrow += u64::from(range != victory_xlat::analysis::FRange::FULL);
                    let y = f32::from_bits(x as u32);
                    let ok = if y.is_nan() {
                        range.nan
                    } else if y == 0.0 {
                        if y.is_sign_negative() { range.neg_zero } else { range.pos_zero }
                    } else {
                        range.lo <= y && y <= range.hi
                    };
                    if !ok {
                        bad = Some(format!("%{} = {y:e} ({:#x}) outside {range:?}", v.0, x));
                    }
                }
            });
            assert!(result.is_ok(), "round {round}: {result:?}");
            if let Some(bad) = bad {
                panic!("round {round} with {ud:x?}: {bad}\n{f}");
            }
        }
    }
    // The check means something only if many ranges are narrower than "anything".
    assert!(narrow * 4 > checked, "{narrow} narrow of {checked}");
    eprintln!("{checked} values checked, {narrow} against a narrowed range");
}
