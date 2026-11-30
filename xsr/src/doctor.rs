//! `xsr doctor`: what is installed, what is built, and what each missing piece blocks.

use crate::paths::Paths;
use std::path::PathBuf;
use std::process::Command;

fn on_path(cmd: &str) -> Option<PathBuf> {
    let out = Command::new(if cfg!(windows) { "where" } else { "which" }).arg(cmd).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).lines().next().map(|l| PathBuf::from(l.trim()))
}

fn vswhere() -> Option<String> {
    let pf = std::env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".into());
    let exe = PathBuf::from(pf).join(r"Microsoft Visual Studio\Installer\vswhere.exe");
    let out = Command::new(exe)
        .args(["-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"])
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

struct Row {
    ok: bool,
    what: &'static str,
    detail: String,
    needed_for: &'static str,
}

pub fn run(p: &Paths) -> i32 {
    let mut rows = Vec::new();
    let mut add = |ok: bool, what: &'static str, detail: String, needed_for: &'static str| rows.push(Row { ok, what, detail, needed_for });

    let found = |c: &str| on_path(c).map(|p| p.display().to_string());
    let t = found("cargo");
    add(t.is_some(), "cargo (Rust)", t.unwrap_or_default(), "runtime, xsr (rustup takes the runtime's pinned toolchain)");
    let t = found("python");
    add(t.is_some(), "python 3.12+", t.unwrap_or_default(), "build.py, tools/");
    if cfg!(windows) {
        let vs = vswhere();
        add(vs.is_some(), "Visual Studio C++ tools", vs.unwrap_or_default(), "linking the runtime, xsr_host.dll");
    } else {
        let wine = std::env::var("XSR_WINE").ok().or_else(|| found("wine"));
        add(wine.is_some(), "Wine (or XSR_WINE)", wine.unwrap_or_default(), "running a title: it and the runtime are Windows programs");
        let t = found("x86_64-w64-mingw32-gcc");
        add(t.is_some(), "MinGW-w64 compiler", t.unwrap_or_default(), "building xsr_host.dll for Windows");
    }

    let host = p.host_dir().join("xsr_host.dll");
    add(host.is_file(), "PC host (xsr_host.dll)", host.display().to_string(), "PC presentation and controllers (python build.py host)");
    let x = p.victory();
    add(x.is_some(), "runtime (victory.exe)", x.map(|p| p.display().to_string()).unwrap_or_default(), "running a title (python build.py victory)");

    let mut missing = 0;
    for r in &rows {
        if !r.ok {
            missing += 1;
        }
        println!("{} {:<32} {:<60} [{}]", if r.ok { "ok  " } else { "--  " }, r.what, r.detail, r.needed_for);
    }
    println!("\nrepository: {}", p.repo.display());
    if missing > 0 {
        println!("{missing} item(s) missing; each line says what it blocks.");
    }
    0
}
