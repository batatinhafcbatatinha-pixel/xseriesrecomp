//! The prototype over a corpus folder: per compute program how much of it has a lifting
//! rule and whether it translates (or what refuses it), then the totals.
//!
//! `cargo run -p victory-xlat --example corpus -- <folder> [card-profile.txt]`: with a card
//! profile (lines of `<ms> ms a frame ... [compute <digest>]`), the card time the translated
//! programs stand for.
use std::collections::BTreeMap;

use victory_shader::HwStage;
use victory_xlat::{corpus, rules, survey_program, translate};

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("corpus folder");
    let profile = args.next().map(|p| std::fs::read_to_string(p).expect("card profile")).unwrap_or_default();
    // Digest -> ms a frame, summed over the lines that name it as the compute program.
    let mut ms: BTreeMap<String, f64> = BTreeMap::new();
    let mut all_ms = 0.0;
    for line in profile.lines() {
        // (the log repeats the profile; the last one counts)
        if line.contains("kinds together") {
            ms.clear();
            all_ms = 0.0;
        }
        let Some(at) = line.find(" ms a frame in ") else { continue };
        let Some(t) = line[..at].split_whitespace().last().and_then(|t| t.parse::<f64>().ok()) else { continue };
        all_ms += t;
        if let Some(at) = line.find("[compute ") {
            *ms.entry(line[at + 9..at + 25].to_string()).or_default() += t;
        }
    }
    // `XLAT_EXPLAIN=<digest>`: that program's proofs that needed a join, by machine offset.
    let explain = std::env::var("XLAT_EXPLAIN").ok();
    let mut explained: Vec<(&'static str, u32)> = Vec::new();
    let (mut programs, mut compute, mut ok) = (0, 0, 0);
    let (mut covered, mut total) = (0usize, 0usize);
    let mut why: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    let mut stats = rules::Stats::default();
    let (mut survey, mut surveyed, mut ms_survey) = (rules::Stats::default(), 0, 0.0);
    let mut missing: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let (mut ms_ok, mut ms_cs) = (0.0, 0.0);
    for f in corpus::files(dir.as_ref()) {
        let Some(native) = corpus::program(&std::fs::read(&f).unwrap()) else { continue };
        programs += 1;
        if native.stage != HwStage::Cs {
            continue;
        }
        compute += 1;
        let digest = corpus::digest(&f);
        let t = ms.get(&digest).copied().unwrap_or(0.0);
        ms_cs += t;
        let lifted = match survey_program(&native) {
            Ok((l, st, ops)) => {
                covered += l.covered;
                total += l.total;
                surveyed += 1;
                survey.add(&st);
                ms_survey += t;
                for (name, n) in &l.missing {
                    let slot = missing.entry(name).or_default();
                    slot.0 += 1;
                    slot.1 += n;
                }
                if explain.as_deref() == Some(digest.as_str()) {
                    explained = st.proofs.iter().filter(|p| p.2).map(|p| (p.0, p.1)).collect();
                }
                format!("{}/{} ops {}->{} legacy {:?} minmax {:?} (via a join {}) shift {:?} mul24 {:?} bfe {:?}", l.covered, l.total, ops.0, ops.1, st.legacy, st.minmax, st.via_join, st.shift, st.mul24, st.bfe)
            }
            Err(e) => format!("not surveyed ({e})"),
        };
        match translate(&native, true) {
            Ok(x) => {
                ok += 1;
                ms_ok += t;
                stats.add(&x.stats);
                println!("{digest} {t:5.2} ms  {lifted}  TRANSLATED ops {} -> {}", x.ops.0, x.ops.1);
            }
            Err(e) => {
                let e = e.to_string();
                let reason = e.split(": ").last().unwrap_or(&e).to_string();
                let slot = why.entry(reason.clone()).or_default();
                slot.0 += 1;
                slot.1 += t;
                println!("{digest} {t:5.2} ms  {lifted}  refused: {reason}");
            }
        }
    }
    println!("\nprograms {programs}, compute {compute}, translated {ok}");
    println!("surveyed {surveyed} ({ms_survey:.1} ms a frame): instructions with a lifting rule {covered} of {total} ({:.1}%)", 100.0 * covered as f64 / total.max(1) as f64);
    let pair = |p: (u32, u32)| format!("{} of {} ({:.0}%)", p.0, p.0 + p.1, 100.0 * f64::from(p.0) / f64::from((p.0 + p.1).max(1)));
    println!("survey, emulations a proof drops (OFFLINE, UNPROVEN ON THE CARD): legacy multiply {}, min/max zeros {}, shift count {}, 24-bit multiply {}, bit field {}; legacy and min/max proofs through a join {}", pair(survey.legacy), pair(survey.minmax), pair(survey.shift), pair(survey.mul24), pair(survey.bfe), survey.via_join);
    println!("survey clean-up: folded {}, numbered {}, dead {}", survey.folded, survey.numbered, survey.dead);
    for (rule, offset) in explained.iter().take(40) {
        println!("explain: {rule} at {offset:#x}");
    }
    let mut missing: Vec<_> = missing.into_iter().collect();
    missing.sort_by(|a, b| b.1.1.cmp(&a.1.1));
    let list: Vec<String> = missing.iter().take(60).map(|(n, (p, c))| format!("{n}:{p}/{c}")).collect();
    println!("without a rule (name:programs/instances): {}", list.join(" "));
    println!("card time: profile {all_ms:.1} ms a frame, compute programs of the corpus {ms_cs:.1}, translated {ms_ok:.1}");
    println!("translated programs: legacy {:?} minmax {:?} shift {:?} mul24 {:?} bfe {:?}", stats.legacy, stats.minmax, stats.shift, stats.mul24, stats.bfe);
    let mut why: Vec<_> = why.into_iter().collect();
    why.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (reason, (n, t)) in why {
        println!("{n:4} programs {t:6.2} ms  {reason}");
    }
}
