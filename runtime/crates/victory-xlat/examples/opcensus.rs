//! Opcode census of a corpus folder: per stage, in how many programs each opcode occurs.
use std::collections::BTreeMap;

use victory_shader::{HwStage, spill};
use victory_xlat::corpus;

fn main() {
    let dir = std::env::args().nth(1).expect("corpus folder");
    let mut by: BTreeMap<(bool, &'static str), (usize, usize)> = BTreeMap::new();
    let mut n = [0usize; 2];
    for f in corpus::files(dir.as_ref()) {
        let Some(native) = corpus::program(&std::fs::read(&f).unwrap()) else { continue };
        let Ok(p) = spill::build(&native) else { continue };
        let cs = native.stage == HwStage::Cs;
        n[usize::from(cs)] += 1;
        let mut seen = BTreeMap::new();
        for i in p.blocks.iter().flat_map(|b| &b.insts) {
            *seen.entry(i.name()).or_insert(0usize) += 1;
        }
        if cs {
            println!("CS {} wave64={} blocks={} insts={} ops={}", corpus::digest(&f), native.wave64, p.blocks.len(), seen.values().sum::<usize>(), seen.len());
        }
        for (name, c) in seen {
            let e = by.entry((cs, name)).or_default();
            e.0 += 1;
            e.1 += c;
        }
    }
    println!("programs: other {} compute {}", n[0], n[1]);
    for ((cs, name), (progs, count)) in by {
        println!("{} {name} {progs} {count}", if cs { "cs" } else { "gfx" });
    }
}
