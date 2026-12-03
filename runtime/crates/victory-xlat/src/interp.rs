//! Reference execution of the semantic IR for one lane: what each operation MEANS, written
//! once, so that a rule ([`crate::rules`]) can be checked by running a function before and
//! after it on the same inputs.
//!
//! A plain form ([`Op::ShlPlain`], [`Op::FMinPlain`]...) run outside what its rule had to
//! prove is an error here, not some value: a rule that fires wrongly fails the comparison
//! instead of happening to agree.

use std::collections::HashMap;

use crate::sir::{Addressing, BOOL, FPred, Func, IPred, Input, Op, Term};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Env {
    pub user_data: Vec<u32>,
    pub thread: [u32; 3],
    pub group: [u32; 3],
    /// Raw views by heap index, in dwords.
    pub buffers: HashMap<u32, Vec<u32>>,
}

const STEPS: usize = 1 << 20;

fn f(x: u64) -> f32 {
    f32::from_bits(x as u32)
}

fn b(x: f32) -> u64 {
    u64::from(x.to_bits())
}

fn fcmp(p: FPred, x: f32, y: f32) -> bool {
    match x.partial_cmp(&y) {
        None => p.unordered,
        Some(std::cmp::Ordering::Less) => p.lt,
        Some(std::cmp::Ordering::Equal) => p.eq,
        Some(std::cmp::Ordering::Greater) => p.gt,
    }
}

fn icmp(p: IPred, x: u32, y: u32) -> bool {
    let (sx, sy) = (x as i32, y as i32);
    match p {
        IPred::Eq => x == y,
        IPred::Ne => x != y,
        IPred::Ult => x < y,
        IPred::Ule => x <= y,
        IPred::Ugt => x > y,
        IPred::Uge => x >= y,
        IPred::Slt => sx < sy,
        IPred::Sle => sx <= sy,
        IPred::Sgt => sx > sy,
        IPred::Sge => sx >= sy,
    }
}

/// The console's minimum or maximum: the number of a number and no number; of two zeros
/// the negative one for the minimum, the positive one for the maximum.
pub fn min_max(max: bool, x: f32, y: f32) -> f32 {
    if x.is_nan() {
        return y;
    }
    if y.is_nan() {
        return x;
    }
    if x == 0.0 && y == 0.0 {
        let (bx, by) = (x.to_bits(), y.to_bits());
        return f32::from_bits(if max { bx & by } else { bx | by });
    }
    if (x > y) == max { x } else { y }
}

pub fn legacy_mul(x: f32, y: f32) -> f32 {
    if x == 0.0 || y == 0.0 { 0.0 } else { x * y }
}

pub fn bfe(x: u32, off: u32, w: u32, signed: bool) -> u32 {
    let off = off & 31;
    let shifted = if signed { ((x as i32) >> off) as u32 } else { x >> off };
    if w >= 32 {
        return shifted;
    }
    let r = shifted & ((1u32 << w) - 1);
    if !signed || w == 0 {
        return r;
    }
    let left = 32 - w;
    (((r << left) as i32) >> left) as u32
}

/// Runs the lane to its end. Stores land in `env`.
pub fn run(func: &Func, env: &mut Env) -> Result<(), String> {
    trace(func, env, &mut |_, _| {})
}

/// [`run`], telling `seen` every value an instruction makes (each time it runs).
pub fn trace(func: &Func, env: &mut Env, seen: &mut dyn FnMut(crate::sir::Val, u64)) -> Result<(), String> {
    let mut vals: Vec<u64> = vec![0; func.insts.len()];
    // Leaves are in no block.
    for (n, i) in func.insts.iter().enumerate() {
        if i.block != usize::MAX {
            continue;
        }
        vals[n] = match i.op {
            Op::Const(k) => k,
            Op::Undef => 0,
            Op::Input(Input::UserData(k)) => u64::from(env.user_data.get(k as usize).copied().unwrap_or(0)),
            Op::Input(Input::ThreadId(c)) => u64::from(env.thread[usize::from(c)]),
            Op::Input(Input::GroupId(c)) => u64::from(env.group[usize::from(c)]),
            Op::Poison(_) | Op::Unknown { .. } => 0,
            _ => return Err(format!("a leaf {:?}", i.op)),
        };
    }
    let (mut block, mut from) = (0usize, usize::MAX);
    for _ in 0..STEPS {
        // Phis read their arguments together.
        let mut phis = Vec::new();
        for &v in &func.blocks[block].insts {
            let i = func.inst(v);
            if i.op != Op::Phi {
                break;
            }
            let k = func.blocks[block].preds.iter().position(|&p| p == from).ok_or("a phi without its edge")?;
            phis.push((v, vals[i.args[k].0 as usize]));
        }
        for (v, x) in phis {
            vals[v.0 as usize] = x;
            seen(v, x);
        }
        for &v in &func.blocks[block].insts {
            let i = func.inst(v);
            let a = |k: usize| vals[i.args[k].0 as usize];
            let u = |k: usize| a(k) as u32;
            let plain = |ok: bool, what: &str| if ok { Ok(()) } else { Err(format!("%{}: {what}", v.0)) };
            let r: u64 = match &i.op {
                Op::Phi => continue,
                Op::Poison(why) | Op::Unknown { what: why, .. } => return Err(format!("not executable: {why}")),
                Op::Const(_) | Op::Undef | Op::Input(_) => return Err("a leaf in a block".into()),
                Op::Add => u64::from(u(0).wrapping_add(u(1))),
                Op::Sub => u64::from(u(0).wrapping_sub(u(1))),
                Op::Mul => u64::from(u(0).wrapping_mul(u(1))),
                Op::And => a(0) & a(1),
                Op::Or => a(0) | a(1),
                Op::Xor => a(0) ^ a(1),
                Op::Not if i.ty == BOOL => a(0) ^ 1,
                Op::Not => u64::from(!u(0)),
                Op::Shl => u64::from(u(0) << (u(1) & 31)),
                Op::LShr => u64::from(u(0) >> (u(1) & 31)),
                Op::AShr => u64::from(((u(0) as i32) >> (u(1) & 31)) as u32),
                Op::ShlPlain | Op::LShrPlain | Op::AShrPlain => {
                    plain(u(1) < 32, "a plain shift by 32 or more")?;
                    u64::from(match i.op {
                        Op::ShlPlain => u(0) << u(1),
                        Op::LShrPlain => u(0) >> u(1),
                        _ => ((u(0) as i32) >> u(1)) as u32,
                    })
                }
                Op::MulHi { signed: false } => (u64::from(u(0)) * u64::from(u(1))) >> 32,
                Op::MulHi { signed: true } => {
                    u64::from(((i64::from(u(0) as i32) * i64::from(u(1) as i32)) >> 32) as u32)
                }
                Op::Mul24 { signed: false } => u64::from((u(0) & 0xFF_FFFF).wrapping_mul(u(1) & 0xFF_FFFF)),
                Op::Mul24 { signed: true } => {
                    let s = |x: u32| ((x << 8) as i32) >> 8;
                    u64::from(s(u(0)).wrapping_mul(s(u(1))) as u32)
                }
                Op::UMin => u64::from(u(0).min(u(1))),
                Op::UMax => u64::from(u(0).max(u(1))),
                Op::SMin => u64::from((u(0) as i32).min(u(1) as i32) as u32),
                Op::SMax => u64::from((u(0) as i32).max(u(1) as i32) as u32),
                Op::Bfe { signed } => u64::from(bfe(u(0), u(1), u(2), *signed)),
                Op::BitRev => u64::from(u(0).reverse_bits()),
                Op::CountBits => u64::from(u(0).count_ones()),
                Op::FindLsb => u64::from(if u(0) == 0 { u32::MAX } else { u(0).trailing_zeros() }),
                Op::FAdd => b(f(a(0)) + f(a(1))),
                Op::FSub => b(f(a(0)) - f(a(1))),
                Op::FMul => b(f(a(0)) * f(a(1))),
                Op::LegacyMul => b(legacy_mul(f(a(0)), f(a(1)))),
                Op::Fma => b(f(a(0)).mul_add(f(a(1)), f(a(2)))),
                Op::FMin => b(min_max(false, f(a(0)), f(a(1)))),
                Op::FMax => b(min_max(true, f(a(0)), f(a(1)))),
                Op::FMinPlain | Op::FMaxPlain => {
                    let (x, y) = (f(a(0)), f(a(1)));
                    plain(!(x == 0.0 && y == 0.0 && x.to_bits() != y.to_bits()), "a plain min/max of unlike zeros")?;
                    b(min_max(i.op == Op::FMaxPlain, x, y))
                }
                Op::FNeg => a(0) ^ 0x8000_0000,
                Op::FAbs => a(0) & 0x7FFF_FFFF,
                Op::Saturate => {
                    let x = f(a(0));
                    b(if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) })
                }
                Op::Rcp => b(1.0 / f(a(0))),
                Op::Rsq => b(1.0 / f(a(0)).sqrt()),
                Op::Sqrt => b(f(a(0)).sqrt()),
                Op::Floor => b(f(a(0)).floor()),
                Op::Ceil => b(f(a(0)).ceil()),
                Op::Trunc => b(f(a(0)).trunc()),
                Op::RoundEven => b(f(a(0)).round_ties_even()),
                Op::Exp2 => b(f(a(0)).exp2()),
                Op::Log2 => b(f(a(0)).log2()),
                Op::UToF => b(u(0) as f32),
                Op::SToF => b(u(0) as i32 as f32),
                Op::FToU => u64::from(f(a(0)) as u32),
                Op::FToS => u64::from((f(a(0)) as i32) as u32),
                Op::Bits | Op::Float => a(0),
                Op::ZExt => a(0),
                Op::ICmp(p) => u64::from(icmp(*p, u(0), u(1))),
                Op::FCmp(p) => u64::from(fcmp(*p, f(a(0)), f(a(1)))),
                Op::Select => {
                    if a(0) != 0 {
                        a(1)
                    } else {
                        a(2)
                    }
                }
                Op::Wave(_) => return Err("a wave operation in one lane".into()),
                Op::Buffer { .. } => a(0),
                Op::RawLoad(Addressing::Offset) => {
                    let buf = env.buffers.get(&u(0)).ok_or("an unbound buffer")?;
                    u64::from(buf.get((u(1) / 4) as usize).copied().unwrap_or(0))
                }
                Op::RawStore(Addressing::Offset) => {
                    if a(3) != 0 {
                        let buf = env.buffers.get_mut(&u(0)).ok_or("an unbound buffer")?;
                        if let Some(slot) = buf.get_mut((u(1) / 4) as usize) {
                            *slot = u(2);
                        }
                    }
                    0
                }
                Op::RawLoad(Addressing::Indexed) | Op::RawStore(Addressing::Indexed) => {
                    return Err("an indexed access".into());
                }
            };
            vals[v.0 as usize] = r;
            seen(v, r);
        }
        from = block;
        block = match func.blocks[block].term {
            Term::Return => return Ok(()),
            Term::Jump(t) => t,
            Term::Branch { cond, taken, not_taken } => {
                if vals[cond.0 as usize] != 0 {
                    taken
                } else {
                    not_taken
                }
            }
        };
    }
    Err("too many steps".into())
}

/// Whether two functions leave the same memory from the same start.
pub fn same(a: &Func, b: &Func, env: &Env) -> Result<(), String> {
    let (mut ea, mut eb) = (env.clone(), env.clone());
    run(a, &mut ea).map_err(|e| format!("before: {e}"))?;
    run(b, &mut eb).map_err(|e| format!("after: {e}"))?;
    if ea.buffers != eb.buffers {
        return Err(format!("memory differs: {:x?} / {:x?}", ea.buffers, eb.buffers));
    }
    Ok(())
}

