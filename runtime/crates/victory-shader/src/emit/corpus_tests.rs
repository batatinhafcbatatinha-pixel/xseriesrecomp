//! Offline measurements over containers as a title has them (`.cdxil` files, written by the
//! `translate` command's `VICTORY_DUMP_MATCH`): ignored unless asked for, and skipped without
//! `VICTORY_CORPUS` (a folder of them).
//!
//! `cargo test -p victory-shader --lib corpus -- --ignored --nocapture`: each container's
//! census (`bitcode::census`) with the console-level passes (`ir::opt`) off and on, and the
//! totals; with `VICTORY_CORPUS_DUMP` (a folder) each module's `dxc -dumpbin` text too.
//! `VICTORY_CORPUS_WAVE`: the host wave (32 when unset).

use super::census;

fn corpus() -> Vec<std::path::PathBuf> {
    let Some(dir) = std::env::var_os("VICTORY_CORPUS") else {
        return Vec::new();
    };
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "cdxil"))
        .collect();
    files.sort();
    files
}

fn count(c: &census::Census, kind: &str) -> u32 {
    c.counts[census::KINDS.iter().position(|k| *k == kind).unwrap()]
}

fn dump(dxil: &[u8], to: &std::path::Path) {
    let dxc = match std::env::var_os("VICTORY_PC_DXC") {
        Some(p) => std::path::PathBuf::from(p),
        None => match super::validator::Validator::default_path() {
            Some(p) => p.with_file_name("dxc.exe"),
            None => return,
        },
    };
    let file = to.with_extension("dxil");
    std::fs::write(&file, dxil).unwrap();
    if let Ok(out) = std::process::Command::new(dxc).arg("-dumpbin").arg(&file).output() {
        std::fs::write(to, &out.stdout).unwrap();
    }
}

#[test]
#[ignore = "a measurement over VICTORY_CORPUS"]
fn corpus_census() {
    let wave = std::env::var("VICTORY_CORPUS_WAVE").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    super::set_host_max_wave(wave);
    let out = std::env::var_os("VICTORY_CORPUS_DUMP").map(std::path::PathBuf::from);
    let kinds = ["total", "arith", "bitcast", "select", "math_call", "phi", "handle", "buffer_load"];
    let mut sums = [[0u64; 8]; 2];
    let mut validator = super::validator::Validator::default_path().and_then(|p| super::validator::Validator::load(Some(&p)).ok());
    let mut invalid = 0;
    // `VICTORY_CORPUS_WEIGHTS`: lines of `<hash> <weight>` (a program's time a frame): the
    // totals weighted by them too.
    let weights: std::collections::HashMap<String, f64> = std::env::var_os("VICTORY_CORPUS_WEIGHTS")
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|t| {
            t.lines()
                .filter_map(|l| l.split_once(' '))
                .filter_map(|(h, w)| Some((h.to_owned(), w.trim().parse().ok()?)))
                .collect()
        })
        .unwrap_or_default();
    let mut weighted = [0f64; 2];
    for file in corpus() {
        let bytes = std::fs::read(&file).unwrap();
        let mut line = file.file_name().unwrap().to_string_lossy().chars().take(40).collect::<String>();
        let mut both = Vec::new();
        for (n, on) in [false, true].into_iter().enumerate() {
            crate::ir::opt::TEST_IR.set(Some(on));
            let _ = census::take(&[]);
            let Ok(shader) = super::translate(&bytes) else {
                line += " (does not translate)";
                break;
            };
            let Some(c) = census::take(&shader.dxil) else {
                break;
            };
            if let Some(v) = validator.as_mut() {
                let mut dxil = shader.dxil.clone();
                if let Err(e) = v.validate(&mut dxil) {
                    invalid += 1;
                    line += &format!(" (ir {on}: invalid: {})", e.lines().find(|l| l.contains("error")).unwrap_or(""));
                }
            }
            if let Some(dir) = &out {
                std::fs::create_dir_all(dir).unwrap();
                let stem = file.file_stem().unwrap().to_string_lossy().into_owned();
                dump(&shader.dxil, &dir.join(format!("{stem}.ir{n}.txt")));
            }
            both.push(c);
        }
        crate::ir::opt::TEST_IR.set(None);
        if both.len() == 2 {
            for (n, c) in both.iter().enumerate() {
                for (k, kind) in kinds.iter().enumerate() {
                    sums[n][k] += u64::from(count(c, kind));
                }
            }
            line += &format!(" total {} -> {}", count(&both[0], "total"), count(&both[1], "total"));
            let stem = file.file_stem().unwrap().to_string_lossy().into_owned();
            if let Some(w) = stem.rsplit('.').next().and_then(|h| weights.get(h)) {
                for (n, c) in both.iter().enumerate() {
                    weighted[n] += w * f64::from(count(c, "total"));
                }
            }
        }
        println!("{line}");
    }
    for (k, kind) in kinds.iter().enumerate() {
        println!("{kind:12} {:8} -> {:8}", sums[0][k], sums[1][k]);
    }
    println!("validated: {}; invalid {invalid}", validator.is_some());
    if weighted[0] > 0.0 {
        println!("time-weighted total {:.0} -> {:.0} ({:+.1}%)", weighted[0], weighted[1], 100.0 * (weighted[1] / weighted[0] - 1.0));
    }
}
