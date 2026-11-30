//! xsr: the front end of this repository. It inspects an Xbox Series dump and starts it on the runtime.
//!
//!   xsr doctor                       what is installed and built
//!   xsr profiles                     title profiles found in titles/*.json (optional, local)
//!   xsr inspect <folder|exe> [--json]
//!   xsr verify  <folder> [--profile ID] [--full]
//!   xsr run     <folder|exe> [--run-dir DIR] [--plan-only] [--profile ID] [-- title args]
//!
//! Nothing here decrypts packages. Titles must be dumps whose files are already readable.
//! The runtime is the one in runtime/ (`victory`, built with `python build.py victory`).

mod config;
mod doctor;
mod paths;
mod profile;
mod resolve;
mod title;

use paths::Paths;
use profile::Profile;
use resolve::{Provider, Resolver};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use title::Console;

struct Args {
    pos: Vec<String>,
    flags: Vec<(String, Option<String>)>,
    rest: Vec<String>,
}

const VALUE_FLAGS: &[&str] = &["--profile", "--runtime", "--run-dir", "--hash-limit-mb"];

fn parse_args(raw: &[String]) -> Args {
    let mut a = Args { pos: vec![], flags: vec![], rest: vec![] };
    let mut i = 0;
    while i < raw.len() {
        let s = &raw[i];
        if s == "--" {
            a.rest = raw[i + 1..].to_vec();
            break;
        } else if VALUE_FLAGS.contains(&s.as_str()) {
            a.flags.push((s.clone(), raw.get(i + 1).cloned()));
            i += 1;
        } else if s.starts_with("--") {
            a.flags.push((s.clone(), None));
        } else {
            a.pos.push(s.clone());
        }
        i += 1;
    }
    a
}

impl Args {
    fn has(&self, f: &str) -> bool {
        self.flags.iter().any(|(k, _)| k == f)
    }
    fn val(&self, f: &str) -> Option<&str> {
        self.flags.iter().find(|(k, _)| k == f).and_then(|(_, v)| v.as_deref())
    }
}

fn usage() -> ExitCode {
    eprintln!("{}", include_str!("main.rs").lines().skip(2).take(7).map(|l| l.trim_start_matches("//!")).collect::<Vec<_>>().join("\n"));
    ExitCode::from(2)
}

fn pick_profile<'a>(p: &Paths, root: &Path, profiles: &'a [Profile], wanted: Option<&str>) -> Result<Option<&'a Profile>, String> {
    if let Some(id) = wanted {
        return profiles.iter().find(|x| x.id == id).map(Some).ok_or_else(|| format!("no profile '{id}' in titles/"));
    }
    Ok(profile::detect(&p.repo, root, profiles).map(|(prof, ok, total)| {
        eprintln!("profile: {} ({ok}/{total} files match by size)", prof.id);
        prof
    }))
}

fn console_name(c: Console) -> &'static str {
    match c {
        Console::Series => "Xbox Series X|S",
        Console::XboxOneGdk => "Xbox One (GDK)",
        Console::XboxOneEra => "Xbox One (ERA)",
        Console::Pc => "PC build",
        Console::Unknown => "unknown",
    }
}

fn cmd_inspect(p: &Paths, a: &Args) -> Result<i32, String> {
    let path = PathBuf::from(a.pos.get(1).ok_or("inspect: give a folder or executable")?);
    let t = title::inspect(&path)?;
    let profiles = profile::load_all(&p.repo);
    let prof = pick_profile(p, &t.root, &profiles, a.val("--profile"))?;
    let mut r = Resolver::new();
    let res = r.resolve(&t.root, &t.imports);
    if a.has("--json") {
        let v = serde_json::json!({ "title": t, "profile": prof.map(|x| &x.id), "imports": res });
        println!("{}", serde_json::to_string_pretty(&v).unwrap());
        return Ok(0);
    }
    println!("folder     {}", t.root.display());
    if let Some(m) = &t.manifest {
        println!("manifest   {} name={} version={} title id={}", m.kind, m.identity_name.as_deref().unwrap_or("-"), m.version.as_deref().unwrap_or("-"), m.title_id.as_deref().unwrap_or("-"));
    }
    println!("console    {} ({})", console_name(t.console), t.evidence.join("; "));
    match (&t.exe, &t.exe_problem) {
        (Some(e), _) => println!("executable {}", e.display()),
        (None, Some(why)) => println!("executable none: {why}"),
        _ => {}
    }
    if let Some(pr) = prof {
        println!("profile    {} - {}", pr.id, pr.name);
    }
    if !res.is_empty() {
        println!("\nimports ({} DLLs):", res.len());
        for d in &res {
            let who = match &d.provider {
                Provider::Title(_) => "title".to_string(),
                Provider::Host(_) => "host".to_string(),
                Provider::ApiSet => "api set".to_string(),
                Provider::Missing => "runtime".to_string(),
            };
            let miss = if d.missing_functions.is_empty() { String::new() } else { format!("  {} missing", d.missing_functions.len()) };
            println!("  {:<44} {:>5} fns  {:<8}{}", d.dll, d.functions, who, miss);
        }
        let n = resolve::missing_lines(&res).len();
        println!("\n{n} imported function(s) are left to the runtime's built-in console libraries");
    }
    Ok(0)
}

fn cmd_verify(p: &Paths, a: &Args) -> Result<i32, String> {
    let root = PathBuf::from(a.pos.get(1).ok_or("verify: give the game folder")?);
    let profiles = profile::load_all(&p.repo);
    let prof = pick_profile(p, &root, &profiles, a.val("--profile"))?.ok_or("no profile matches this folder (give --profile ID)")?;
    let m = profile::load_manifest(&p.repo, prof).ok_or("the profile has no readable file manifest")?;
    let limit = if a.has("--full") {
        u64::MAX
    } else {
        a.val("--hash-limit-mb").and_then(|v| v.parse::<u64>().ok()).unwrap_or(64) << 20
    };
    let r = profile::verify(&root, &m, limit);
    println!("{}: {}/{} files ok ({} hashed)", prof.id, r.ok, r.checked, r.hashed);
    for (label, list) in [("missing", &r.missing), ("wrong size", &r.wrong_size), ("wrong SHA-256", &r.wrong_hash)] {
        for x in list.iter() {
            println!("  {label}: {x}");
        }
    }
    if !a.has("--full") {
        println!("(files over {} MiB were checked by size only; --full hashes everything)", limit >> 20);
    }
    Ok(if r.ok == r.checked { 0 } else { 1 })
}

fn status(c: &mut Command) -> Result<i32, String> {
    eprintln!("> {:?}", c);
    c.status().map(|s| s.code().unwrap_or(1)).map_err(|e| e.to_string())
}

fn cmd_run(p: &Paths, a: &Args) -> Result<i32, String> {
    let path = PathBuf::from(a.pos.get(1).ok_or("run: give a folder or executable")?);
    if let Some(other) = a.val("--runtime").filter(|r| *r != "victory") {
        return Err(format!("--runtime {other}: the only runtime is victory (runtime/)"));
    }
    let t = title::inspect(&path)?;
    let profiles = profile::load_all(&p.repo);
    let prof = pick_profile(p, &t.root, &profiles, a.val("--profile"))?;
    let Some(exe) = t.exe.clone() else {
        eprintln!("cannot run: {}", t.exe_problem.as_deref().unwrap_or("no executable"));
        return Ok(3);
    };
    let runtime = "victory";
    if t.console == Console::Pc {
        return Err("this is a PC build: run it directly".into());
    }
    if t.console == Console::Unknown {
        eprintln!("warning: console not recognised; trying the runtime anyway");
    }
    let run_dir = a.val("--run-dir").map(PathBuf::from).unwrap_or_else(|| {
        let mut s = t.root.clone().into_os_string();
        s.push(".xsr-run");
        PathBuf::from(s)
    });
    let state = run_dir.join(".xsr");
    std::fs::create_dir_all(&state).map_err(|e| e.to_string())?;

    // Written down before anything runs: the imports neither the title nor the host answers. The runtime
    // answers console libraries with its built-in modules; this list is what it has to cover.
    let mut r = Resolver::new();
    let res = r.resolve(&t.root, &t.imports);
    let missing = resolve::missing_lines(&res);
    std::fs::write(state.join("missing_imports.txt"), missing.join("\n")).map_err(|e| e.to_string())?;
    std::fs::write(state.join("plan.json"), serde_json::to_string_pretty(&serde_json::json!({
        "title": t, "runtime": runtime, "profile": prof.map(|x| &x.id), "imports": res
    })).unwrap()).map_err(|e| e.to_string())?;
    if !missing.is_empty() {
        eprintln!("{} imported function(s) left to the runtime: {}", missing.len(), state.join("missing_imports.txt").display());
    }
    if a.has("--plan-only") {
        return Ok(0);
    }

    let rt = p.victory().ok_or("the runtime is not built (python build.py victory)")?;
    // It reads the game folder in place and writes only to its cache and data folders. They default to
    // the run folder (same drive as the game: the cache of translated shaders and images grows large).
    let home = run_dir.join("victory");
    std::fs::create_dir_all(&home).map_err(|e| format!("{}: {e}", home.display()))?;
    let mut c = paths::win_command(&rt);
    c.arg("run").arg(paths::win_path(&exe)).arg("--execute");
    // XSR_VICTORY_ARGS: options of the runtime's own `run` (`--console series-s`, say), space separated.
    if let Ok(more) = std::env::var("XSR_VICTORY_ARGS") {
        c.args(more.split_whitespace());
    }
    if !a.rest.is_empty() {
        c.arg("--").args(&a.rest);
    }
    c.env("VICTORY_GAME_DIR", paths::win_path(&t.root));
    for (var, dir) in [("VICTORY_CACHE_DIR", "cache"), ("VICTORY_DATA_DIR", "data")] {
        if std::env::var_os(var).is_none() {
            c.env(var, paths::win_path(&home.join(dir)));
        }
    }
    status(c.current_dir(&home))
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let a = parse_args(&raw);
    let p = Paths::discover();
    let rc = match a.pos.first().map(String::as_str) {
        Some("doctor") => Ok(doctor::run(&p)),
        Some("profiles") => {
            for x in profile::load_all(&p.repo) {
                println!("{:<16} {:<14} {}", x.id, x.console, x.name);
                for n in &x.notes {
                    println!("{:<16} {}", "", n);
                }
            }
            Ok(0)
        }
        Some("inspect") => cmd_inspect(&p, &a),
        Some("verify") => cmd_verify(&p, &a),
        Some("run") => cmd_run(&p, &a),
        _ => return usage(),
    };
    match rc {
        Ok(c) => ExitCode::from(c as u8),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
