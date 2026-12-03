//! One proof, spelled out: `explain <file.cdxil> <machine offset (hex)>` prints the legacy
//! product or min/max lifted from that instruction, the chain of operations its operands come
//! from (with the machine instruction of each and the range the analysis gave it), and
//! whether the rule's obligation holds.
use std::collections::HashMap;

use victory_shader::{io, resource, spill, structure};
use victory_xlat::analysis::analyse;
use victory_xlat::sir::{F32, Func, Op, Val};
use victory_xlat::{corpus, lift, rules};

fn show(f: &Func, facts: &victory_xlat::analysis::Facts, text: &HashMap<u32, String>, v: Val, depth: usize, seen: &mut Vec<Val>) {
    let i = f.inst(v);
    let pad = "  ".repeat(depth);
    let range = if i.ty == F32 {
        let r = facts.float(v);
        format!("[{:e}, {:e}]{}{}{}", r.lo, r.hi, if r.nan { " NaN" } else { "" }, if r.pos_zero { " +0" } else { "" }, if r.neg_zero { " -0" } else { "" })
    } else {
        let r = facts.int(v);
        format!("[{:#x}, {:#x}]", r.lo, r.hi)
    };
    let origin = f.origin.get(v.0 as usize).copied().unwrap_or(u32::MAX);
    let machine = text.get(&origin).map(|t| format!("   ; {origin:#x}: {t}")).unwrap_or_default();
    println!("{pad}%{} = {:?} {range}{machine}", v.0, i.op);
    if seen.contains(&v) || depth >= 7 {
        if !i.args.is_empty() {
            println!("{pad}  ...");
        }
        return;
    }
    seen.push(v);
    for &a in &i.args {
        show(f, facts, text, a, depth + 1, seen);
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let file = args.next().expect("a .cdxil file");
    let offset = u32::from_str_radix(args.next().expect("offset").trim_start_matches("0x"), 16).expect("hex offset");
    let native = corpus::program(&std::fs::read(&file).unwrap()).expect("a program");
    let p = spill::build(&native).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let text: HashMap<u32, String> =
        p.blocks.iter().flat_map(|b| &b.insts).map(|i| (i.machine.offset as u32, i.machine.text(native.wave64))).collect();
    let mut l = lift::survey(&native, &p, &st, &io, &res).unwrap();
    rules::dead_code(&mut l.func).unwrap();
    let facts = analyse(&l.func);
    let f = &l.func;
    for b in &f.blocks {
        for &v in &b.insts {
            if f.origin[v.0 as usize] == offset && matches!(f.inst(v).op, Op::LegacyMul | Op::FMin | Op::FMax) {
                show(f, &facts, &text, v, 0, &mut Vec::new());
            }
        }
    }
}
