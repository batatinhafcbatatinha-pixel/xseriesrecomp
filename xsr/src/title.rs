//! Looks at a dumped title without running anything: finds its manifest and main executable,
//! reads the executable's imports and decides which console the build is for.

use crate::config::{self, TitleManifest};
use serde::Serialize;
use std::path::{Path, PathBuf};
use tombox_pe::directories::{parse_delay_imports, parse_imports, ImportEntry};
use tombox_pe::PeFile;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Console {
    /// Xbox Series X|S (GDK, d3d12_xs).
    Series,
    /// Xbox One built with the GDK (d3d12_x).
    XboxOneGdk,
    /// Xbox One ERA (AppxManifest, d3d11_x / WinRT).
    XboxOneEra,
    /// A PC build: nothing to translate.
    Pc,
    Unknown,
}

#[derive(Debug, Clone, Serialize)]
pub struct Import {
    pub dll: String,
    /// Function names; ordinals are written as `#N`.
    pub functions: Vec<String>,
    pub delay: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Title {
    pub root: PathBuf,
    pub manifest: Option<TitleManifest>,
    pub exe: Option<PathBuf>,
    /// Set when no executable could be used, with the reason.
    pub exe_problem: Option<String>,
    pub console: Console,
    pub evidence: Vec<String>,
    pub imports: Vec<Import>,
}

/// Case-insensitive lookup of `rel` (which may contain `\` or `/`) under `root`.
pub fn find_ci(root: &Path, rel: &str) -> Option<PathBuf> {
    let mut cur = root.to_path_buf();
    for part in rel.split(['\\', '/']).filter(|p| !p.is_empty()) {
        let direct = cur.join(part);
        if direct.exists() {
            cur = direct;
            continue;
        }
        let hit = std::fs::read_dir(&cur).ok()?.flatten().find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(part))?;
        cur = hit.path();
    }
    Some(cur)
}

pub fn read_imports(exe: &Path) -> Result<Vec<Import>, String> {
    let data = std::fs::read(exe).map_err(|e| format!("{}: {e}", exe.display()))?;
    let pe = PeFile::parse(&data).map_err(|e| format!("{}: not a PE image ({e:?})", exe.display()))?;
    let mut notes = Vec::new();
    let mut out = Vec::new();
    let names = |f: &[ImportEntry]| -> Vec<String> {
        f.iter()
            .map(|e| match e {
                ImportEntry::ByName { name, .. } => name.clone(),
                ImportEntry::ByOrdinal(o) => format!("#{o}"),
            })
            .collect()
    };
    if let Some(imp) = parse_imports(&pe, &mut notes) {
        for d in imp.dlls {
            out.push(Import { functions: names(&d.functions), dll: d.name, delay: false });
        }
    }
    if let Some(imp) = parse_delay_imports(&pe, &mut notes) {
        for d in imp.dlls {
            out.push(Import { functions: names(&d.functions), dll: d.name, delay: true });
        }
    }
    Ok(out)
}

/// Decide the console from the manifest and the import table. Imports win over the manifest
/// because they are what the code needs at run time.
pub fn classify(manifest: Option<&TitleManifest>, imports: &[Import]) -> (Console, Vec<String>) {
    let mut ev = Vec::new();
    let has = |n: &str| imports.iter().any(|i| i.dll.eq_ignore_ascii_case(n));
    if has("d3d12_xs.dll") {
        ev.push("imports d3d12_xs.dll".into());
        return (Console::Series, ev);
    }
    if has("d3d12_x.dll") {
        ev.push("imports d3d12_x.dll".into());
        return (Console::XboxOneGdk, ev);
    }
    if has("d3d11_x.dll") || (has("combase.dll") && has("kernelx.dll") && manifest.map_or(false, |m| m.kind == "AppxManifest.xml")) {
        ev.push("imports d3d11_x.dll / ERA libraries".into());
        return (Console::XboxOneEra, ev);
    }
    if !imports.is_empty() && !has("kernelx.dll") && !has("xgameruntime.dll") && (has("d3d12.dll") || has("d3d11.dll")) {
        ev.push("imports the PC Direct3D DLLs".into());
        return (Console::Pc, ev);
    }
    if let Some(m) = manifest {
        if m.kind == "AppxManifest.xml" {
            ev.push("AppxManifest.xml without MicrosoftGame.config".into());
            return (Console::XboxOneEra, ev);
        }
        for e in &m.executables {
            match e.target_device_family.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("scarlett") => {
                    ev.push(format!("MicrosoftGame.config: {} TargetDeviceFamily=Scarlett", e.name));
                    return (Console::Series, ev);
                }
                Some("xboxone") => {
                    ev.push(format!("MicrosoftGame.config: {} TargetDeviceFamily=XboxOne", e.name));
                    return (Console::XboxOneGdk, ev);
                }
                _ => {}
            }
        }
    }
    (Console::Unknown, ev)
}

pub fn inspect(path: &Path) -> Result<Title, String> {
    let (root, given_exe) = if path.is_file() {
        (path.parent().unwrap_or(Path::new(".")).to_path_buf(), Some(path.to_path_buf()))
    } else if path.is_dir() {
        (path.to_path_buf(), None)
    } else {
        return Err(format!("{}: not found", path.display()));
    };

    let manifest = if let Some(p) = find_ci(&root, "MicrosoftGame.config") {
        Some(config::parse_game_config(&std::fs::read_to_string(&p).map_err(|e| e.to_string())?)?)
    } else if let Some(p) = find_ci(&root, "AppxManifest.xml") {
        Some(config::parse_appx_manifest(&std::fs::read_to_string(&p).map_err(|e| e.to_string())?)?)
    } else {
        None
    };

    let mut exe_problem = None;
    let exe = match given_exe {
        Some(e) => Some(e),
        None => match &manifest {
            Some(m) if !m.executables.is_empty() => {
                // Prefer the console executable over a PC one if the manifest lists both.
                let pick = m
                    .executables
                    .iter()
                    .find(|e| !e.target_device_family.as_deref().unwrap_or("").eq_ignore_ascii_case("pc"))
                    .unwrap_or(&m.executables[0]);
                match find_ci(&root, &pick.name) {
                    Some(p) => Some(p),
                    None => {
                        exe_problem = Some(format!(
                            "{} lists {} but the package does not contain it (an incomplete dump): \
                             everything that works without code can still run (verify, shaders)",
                            m.kind, pick.name
                        ));
                        None
                    }
                }
            }
            Some(m) => {
                exe_problem = Some(format!("{} lists no executable", m.kind));
                None
            }
            None => {
                exe_problem = Some("no MicrosoftGame.config or AppxManifest.xml in the folder".into());
                None
            }
        },
    };

    let imports = match &exe {
        Some(e) => read_imports(e)?,
        None => Vec::new(),
    };
    let (console, evidence) = classify(manifest.as_ref(), &imports);
    Ok(Title { root, manifest, exe, exe_problem, console, evidence, imports })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn imp(n: &str) -> Import {
        Import { dll: n.into(), functions: vec![], delay: false }
    }

    #[test]
    fn imports_decide() {
        assert_eq!(classify(None, &[imp("KERNELX.dll"), imp("D3D12_XS.dll")]).0, Console::Series);
        assert_eq!(classify(None, &[imp("kernelx.dll"), imp("d3d12_x.dll")]).0, Console::XboxOneGdk);
        assert_eq!(classify(None, &[imp("kernel32.dll"), imp("d3d12.dll")]).0, Console::Pc);
        assert_eq!(classify(None, &[]).0, Console::Unknown);
    }

    #[test]
    fn manifest_decides_without_exe() {
        let m = config::parse_game_config(
            "<Game><ExecutableList><Executable Name=\"a.exe\" TargetDeviceFamily=\"Scarlett\"/></ExecutableList></Game>",
        )
        .unwrap();
        assert_eq!(classify(Some(&m), &[]).0, Console::Series);
    }
}
