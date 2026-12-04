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

/// `VICTORY_SHADER_PIPE` off and on over `VICTORY_CORPUS` (`cargo test -p victory-shader --lib
/// corpus_pipe -- --ignored --nocapture`): per container the host instructions, the bytes of
/// the module and the longest dependency chain (`census` kind `depth`), both ways; then the
/// totals, and the same for the hashes listed in `VICTORY_CORPUS_TOP` (a file of lines whose
/// first 16-hex-digit word is a program hash, e.g. a per-pipeline timing log) in its order.
/// `VICTORY_CORPUS_LIMIT`: at most that many containers (every n-th one of the folder);
/// `VICTORY_CORPUS_DUMP` (a folder): each module's `dxc -dumpbin` text, both ways;
/// `VICTORY_CORPUS_PAUSE` (a path): no translation while that file exists.
#[test]
#[ignore = "a measurement over VICTORY_CORPUS"]
fn corpus_pipe() {
    let wave = std::env::var("VICTORY_CORPUS_WAVE").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    super::set_host_max_wave(wave);
    let mut files = corpus();
    if let Some(limit) = std::env::var("VICTORY_CORPUS_LIMIT").ok().and_then(|v| v.parse::<usize>().ok())
        && limit > 0
        && files.len() > limit
    {
        let step = files.len().div_ceil(limit);
        files = files.into_iter().step_by(step).collect();
    }
    let top: Vec<String> = std::env::var_os("VICTORY_CORPUS_TOP")
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|t| {
            let mut seen = std::collections::HashSet::new();
            t.split(|c: char| !c.is_ascii_hexdigit())
                .filter(|w| w.len() == 16)
                .map(str::to_owned)
                .filter(|w| seen.insert(w.clone()))
                .collect()
        })
        .unwrap_or_default();
    let mut validator = super::validator::Validator::default_path().and_then(|p| super::validator::Validator::load(Some(&p)).ok());
    // Per program: (instructions, bytes, depth) off and on.
    let mut rows: std::collections::HashMap<String, [[u64; 3]; 2]> = std::collections::HashMap::new();
    let (mut sums, mut invalid, mut failed) = ([[0u64; 3]; 2], 0, 0);
    // Translation time, off and on (this build's: a test build is unoptimised).
    let mut seconds = [0f64; 2];
    let pause = std::env::var_os("VICTORY_CORPUS_PAUSE").map(std::path::PathBuf::from);
    for file in files {
        // While that file exists (another measurement runs), wait.
        while pause.as_ref().is_some_and(|p| p.exists()) {
            std::thread::sleep(std::time::Duration::from_secs(10));
        }
        let bytes = std::fs::read(&file).unwrap();
        let stem = file.file_stem().unwrap().to_string_lossy().into_owned();
        let hash = stem.rsplit('.').next().unwrap_or("").to_owned();
        let mut both = [[0u64; 3]; 2];
        let mut ok = true;
        for (n, on) in [false, true].into_iter().enumerate() {
            crate::ir::opt::TEST_PIPE.set(Some(on));
            let _ = census::take(&[]);
            let started = std::time::Instant::now();
            let Ok(shader) = super::translate(&bytes) else {
                ok = false;
                break;
            };
            seconds[n] += started.elapsed().as_secs_f64();
            let Some(c) = census::take(&shader.dxil) else {
                ok = false;
                break;
            };
            if let Some(v) = validator.as_mut() {
                let mut dxil = shader.dxil.clone();
                if let Err(e) = v.validate(&mut dxil) {
                    invalid += 1;
                    println!("{stem}: pipe {on}: invalid: {}", e.lines().find(|l| l.contains("error")).unwrap_or(""));
                }
            }
            both[n] = [u64::from(count(&c, "total")), shader.dxil.len() as u64, u64::from(count(&c, "depth"))];
            if let Some(dir) = std::env::var_os("VICTORY_CORPUS_DUMP").map(std::path::PathBuf::from) {
                std::fs::create_dir_all(&dir).unwrap();
                dump(&shader.dxil, &dir.join(format!("{stem}.pipe{n}.txt")));
            }
        }
        crate::ir::opt::TEST_PIPE.set(None);
        if !ok {
            failed += 1;
            continue;
        }
        for n in 0..2 {
            for k in 0..3 {
                sums[n][k] += both[n][k];
            }
        }
        rows.insert(hash, both);
    }
    let pct = |a: u64, b: u64| if a == 0 { 0.0 } else { 100.0 * (b as f64 / a as f64 - 1.0) };
    println!("| program | instructions | bytes | chain depth |");
    println!("|---|---|---|---|");
    let mut top_sums = [[0u64; 3]; 2];
    for h in &top {
        match rows.get(h) {
            Some(r) => {
                println!(
                    "| {h} | {} -> {} ({:+.1}%) | {} -> {} ({:+.1}%) | {} -> {} ({:+.1}%) |",
                    r[0][0], r[1][0], pct(r[0][0], r[1][0]), r[0][1], r[1][1], pct(r[0][1], r[1][1]), r[0][2], r[1][2], pct(r[0][2], r[1][2])
                );
                for n in 0..2 {
                    for k in 0..3 {
                        top_sums[n][k] += r[n][k];
                    }
                }
            }
            None => println!("| {h} | not in the corpus | | |"),
        }
    }
    for (name, s) in [("listed", top_sums), ("corpus", sums)] {
        println!(
            "| {name} total | {} -> {} ({:+.1}%) | {} -> {} ({:+.1}%) | {} -> {} ({:+.1}%) |",
            s[0][0], s[1][0], pct(s[0][0], s[1][0]), s[0][1], s[1][1], pct(s[0][1], s[1][1]), s[0][2], s[1][2], pct(s[0][2], s[1][2])
        );
    }
    println!("programs {}; not translated {failed}; validated: {}; invalid {invalid}", rows.len(), validator.is_some());
    println!("translation seconds (unoptimised build): {:.1} -> {:.1}", seconds[0], seconds[1]);
}

/// `VICTORY_CORPUS_FILES` (paths split by `;`): per container the memory reads of the module
/// with `VICTORY_GPU_MEM` off and on: buffer loads, page-directory lookups, the longest chain
/// of reads each addressed by the one before (`census` `load_chain`), and all instructions.
#[test]
#[ignore = "a measurement over VICTORY_CORPUS_FILES"]
fn corpus_memory() {
    let Some(list) = std::env::var_os("VICTORY_CORPUS_FILES") else {
        return;
    };
    super::set_host_max_wave(32);
    let kinds = ["buffer_load", "load_dword1", "cbuffer_load", "texture_read", "dir_lookup", "load_chain", "blocks", "total"];
    println!("program | {}", kinds.map(|k| format!("{k} off -> on")).join(" | "));
    for file in list.to_string_lossy().split(';').filter(|f| !f.is_empty()) {
        let bytes = std::fs::read(file).unwrap();
        let name = std::path::Path::new(file).file_stem().unwrap().to_string_lossy().into_owned();
        let mut both = Vec::new();
        for on in [false, true] {
            super::lower::TEST_GPU_MEM.set(Some(on));
            let _ = census::take(&[]);
            match super::translate(&bytes) {
                Ok(shader) => both.push(census::take(&shader.dxil)),
                Err(e) => {
                    println!("{name} | does not translate: {e:?}");
                    break;
                }
            }
        }
        super::lower::TEST_GPU_MEM.set(None);
        if let [Some(a), Some(b)] = &both[..] {
            let cols: Vec<String> = kinds.iter().map(|k| format!("{} -> {}", count(a, k), count(b, k))).collect();
            println!("{name} | {}", cols.join(" | "));
        }
    }
}

/// Per container of `VICTORY_CORPUS`: the wave form it is lowered in, its group barriers and
/// wave operations, and the same with the classified forms (`VICTORY_WAVE_FORM`) on.
/// `cargo test -p victory-shader --lib corpus_wave -- --ignored --nocapture`
#[test]
#[ignore = "a measurement over VICTORY_CORPUS"]
fn corpus_wave_forms() {
    let wave = std::env::var("VICTORY_CORPUS_WAVE").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    super::set_host_max_wave(wave);
    let mut sums = [[0u64; 3]; 2];
    for file in corpus() {
        let bytes = std::fs::read(&file).unwrap();
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        let mut line = format!("{:>16}", name.rsplit('.').nth(1).unwrap_or(""));
        for (n, on) in [false, true].into_iter().enumerate() {
            super::wave_form::TEST_FORM.set(Some(on));
            let _ = census::take(&[]);
            match super::translate(&bytes) {
                Ok(shader) => {
                    let c = census::take(&shader.dxil).unwrap_or_default();
                    let (b, w, t) = (count(&c, "barrier"), count(&c, "wave_op"), count(&c, "total"));
                    sums[n][0] += u64::from(b);
                    sums[n][1] += u64::from(w);
                    sums[n][2] += u64::from(t);
                    line += &format!(" | {} bar {b} wave {w} total {t}", shader.wave_form);
                }
                Err(e) => line += &format!(" | refused: {e}"),
            }
        }
        super::wave_form::TEST_FORM.set(None);
        println!("{line} | {}", &name[..name.len().min(48)]);
    }
    println!("barriers {} -> {}, wave ops {} -> {}, total {} -> {}", sums[0][0], sums[1][0], sums[0][1], sums[1][1], sums[0][2], sums[1][2]);
}

/// `VICTORY_CORPUS_ONE` (a `.cdxil`): its program's blocks as the lowering sees them.
#[test]
#[ignore = "a dump of VICTORY_CORPUS_ONE"]
fn corpus_ir_dump() {
    let Some(f) = std::env::var_os("VICTORY_CORPUS_ONE") else { return };
    let bytes = std::fs::read(f).unwrap();
    let c = crate::dxbc::Container::parse(&bytes).unwrap();
    let dxil = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC)).unwrap();
    let native = crate::native_programs(dxil.data).unwrap().into_iter().find(|p| p.stage == crate::native::HwStage::Cs).unwrap();
    let p = crate::spill::build(&native).unwrap();
    let st = crate::structure::structure(&p).ok();
    println!("wave64 {} io {:?}", native.wave64, native.io);
    for (b, blk) in p.blocks.iter().enumerate() {
        println!("B{b} preds {:?} exit {:?} all {:?}", blk.preds, blk.exit, st.as_ref().map(|s| &s.exits[b]));
        for phi in &blk.phis {
            println!("   phi {:?} {:?} <- {:?}", phi.reg, phi.value, phi.args);
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            let g = st.as_ref().and_then(|s| s.guards[b][i].as_ref()).is_some();
            let r: Vec<String> = inst.reads.iter().map(|(r, v)| format!("{r:?}={}", v.0)).collect();
            let w: Vec<String> = inst.writes.iter().map(|(r, v)| format!("{r:?}={}", v.0)).collect();
            println!("   {i:3}{} {:24} w[{}] r[{}]", if g { "g" } else { " " }, inst.name(), w.join(" "), r.join(" "));
        }
    }
}

/// `VICTORY_RANGE` off and on over `VICTORY_CORPUS` (`cargo test -p victory-shader --lib
/// corpus_range -- --ignored --nocapture`): per container the host instructions, selects and
/// arithmetic (compares and logic among it) both ways; fails if a program has more of any of
/// them with the analysis on, and prints the totals.
#[test]
#[ignore = "a measurement over VICTORY_CORPUS"]
fn corpus_range() {
    let kinds = ["total", "arith", "select"];
    let mut sums = [[0u64; 3]; 2];
    let mut worse = Vec::new();
    let mut changed = 0;
    for file in corpus() {
        let bytes = std::fs::read(&file).unwrap();
        let mut both = Vec::new();
        for on in [false, true] {
            super::bitcode::range::TEST_RANGE.set(Some(on));
            let _ = census::take(&[]);
            let Ok(shader) = super::translate(&bytes) else { break };
            let Some(c) = census::take(&shader.dxil) else { break };
            if let Some(dir) = std::env::var_os("VICTORY_CORPUS_DUMP").map(std::path::PathBuf::from) {
                std::fs::create_dir_all(&dir).unwrap();
                let stem = file.file_stem().unwrap().to_string_lossy().into_owned();
                dump(&shader.dxil, &dir.join(format!("{stem}.range{}.txt", u8::from(on))));
            }
            both.push(kinds.map(|k| count(&c, k)));
        }
        super::bitcode::range::TEST_RANGE.set(None);
        if both.len() != 2 {
            continue;
        }
        for n in 0..2 {
            for k in 0..3 {
                sums[n][k] += u64::from(both[n][k]);
            }
        }
        if both[0] != both[1] {
            changed += 1;
        }
        if (0..3).any(|k| both[1][k] > both[0][k]) {
            worse.push(format!("{} {:?} -> {:?}", file.file_name().unwrap().to_string_lossy(), both[0], both[1]));
        }
    }
    for (k, kind) in kinds.iter().enumerate() {
        println!("{kind:8} {:9} -> {:9}", sums[0][k], sums[1][k]);
    }
    println!("changed {changed}, worse {}", worse.len());
    for w in worse.iter().take(30) {
        println!("worse: {w}");
    }
    assert!(worse.is_empty(), "{} programs worse with VICTORY_RANGE", worse.len());
}
