//! Variants of the OLD translator's output for real programs, to time on the card
//! (front 1's `tools/shaderbench --variants`): same bindings, same code generator, only
//! the emulations of legacy products and of min/max differ.
//!
//! * `base`: as today;
//! * `proven`: the emulation left out where this crate's whole-function analysis proved the
//!   host's own operation equal ([`victory_xlat::hints`]): equal by proof;
//! * `ceiling`: left out everywhere. NOT equal: the most any proof could ever reach.
//!
//! `cargo run -p victory-xlat --example variants -- <corpus folder> <out folder> [digest ...]`
//! (no digests: every compute program). `VICTORY_SHADER_CENSUS=1` adds host instruction counts.
use victory_shader::HwStage;
use victory_shader::emit::door::{Hints, with_hints};
use victory_shader::emit::{census, translate};
use victory_xlat::{corpus, hints};

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("corpus folder");
    let out = std::path::PathBuf::from(args.next().expect("out folder"));
    let only: Vec<String> = args.collect();
    std::fs::create_dir_all(&out).unwrap();
    // As the runtime sets the translator up for the card (and `victory translate` does):
    // `VICTORY_HOST_MAX_WAVE` (32 on the target card), `VICTORY_VIEW_LIMIT` (the null slot at
    // the end of the host's view heap).
    if let Some(n) = std::env::var("VICTORY_HOST_MAX_WAVE").ok().and_then(|v| v.parse().ok()) {
        victory_shader::emit::set_host_max_wave(n);
    }
    if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
        victory_shader::emit::set_view_heap_limit(n);
    }
    println!("| program | legacy proven | min/max proven | vector writes: quiet | join (necessary) | loop exit | cross-lane | guard | host instructions base | guards only | proven | ceiling |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut sums = [0u64; 4];
    let mut validator = victory_shader::emit::validator::Validator::load(victory_shader::emit::validator::Validator::default_path().as_deref()).ok();
    let mut valid = 0;
    let mut sites = [(0usize, 0usize); 2];
    let mut verdicts = [0usize; 5];
    for f in corpus::files(dir.as_ref()) {
        let bytes = std::fs::read(&f).unwrap();
        let digest = corpus::digest(&f);
        if !only.is_empty() && !only.contains(&digest) {
            continue;
        }
        let Some(native) = corpus::program(&bytes) else { continue };
        if native.stage != HwStage::Cs {
            continue;
        }
        let (h, counts, writes) = match hints(&native) {
            Ok(x) => x,
            Err(e) => {
                println!("| {digest} | not analysed: {e} |");
                continue;
            }
        };
        let ceiling = Hints { all_legacy: true, all_minmax: true, all_quiet: true, ..Hints::default() };
        // What the runtime switch does: the guard proofs alone.
        let guards = Hints { quiet: h.quiet.clone(), ..Hints::default() };
        let mut totals = Vec::new();
        for (n, (name, hints)) in [("base", None), ("guards", Some(guards)), ("proven", Some(h)), ("ceiling", Some(ceiling))].into_iter().enumerate() {
            let shader = match hints {
                None => translate(&bytes),
                Some(h) => with_hints(h, || translate(&bytes)),
            };
            match shader {
                Ok(s) => {
                    let total = census::take(&s.dxil).map(|c| c.counts[0]);
                    if let Some(v) = validator.as_mut() {
                        let mut copy = s.dxil.clone();
                        match v.validate(&mut copy) {
                            Ok(()) => valid += 1,
                            Err(e) => println!("{digest}.{name}: DXIL validator: {e}"),
                        }
                    }
                    std::fs::write(out.join(format!("{digest}.{name}.dxil")), &s.dxil).unwrap();
                    sums[n] += u64::from(total.unwrap_or(0));
                    totals.push(total.map_or("-".into(), |t| t.to_string()));
                }
                Err(e) => totals.push(format!("failed: {e}")),
            }
        }
        for k in 0..2 {
            sites[k].0 += counts[k].0;
            sites[k].1 += counts[k].1;
        }
        for k in 0..5 {
            verdicts[k] += writes[k];
        }
        let w: Vec<String> = writes.iter().map(|n| n.to_string()).collect();
        println!("| {digest} | {} of {} | {} of {} | {} | {} |", counts[0].0, counts[0].1, counts[1].0, counts[1].1, w.join(" | "), totals.join(" | "));
    }
    let w: Vec<String> = verdicts.iter().map(|n| n.to_string()).collect();
    println!("| all | {} of {} | {} of {} | {} | {} | {} | {} | {} |", sites[0].0, sites[0].1, sites[1].0, sites[1].1, w.join(" | "), sums[0], sums[1], sums[2], sums[3]);
    println!("{valid} containers passed the DXIL validator; masked liveness gave up {} times", victory_xlat::mask::GAVE_UP.load(std::sync::atomic::Ordering::Relaxed));
}
