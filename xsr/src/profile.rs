//! Title profiles: optional per-title settings in `titles/*.json`. A title runs without one;
//! a profile only adds what is known about a specific build (expected files, notes). Profiles are
//! local (titles/ is not part of the repository) and never contain game data, only names, sizes
//! and hashes.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Profile {
    pub id: String,
    pub name: String,
    pub console: String,
    pub version: Option<String>,
    /// File manifest, relative to the repository: `{ "files": { name: { size, sha256 } } }`.
    pub manifest: Option<String>,
    /// Only `victory` (the runtime in runtime/); kept so older profiles still load.
    pub runtime: Option<String>,
    #[serde(default)]
    pub notes: Vec<String>,
    #[serde(skip)]
    pub path: PathBuf,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FileEntry {
    pub size: u64,
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub files: BTreeMap<String, FileEntry>,
}

pub fn load_all(repo: &Path) -> Vec<Profile> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(repo.join("titles")) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().map_or(true, |x| x != "json") {
            continue;
        }
        match std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| serde_json::from_str::<Profile>(&t).map_err(|e| e.to_string())) {
            Ok(mut prof) => {
                prof.path = p;
                out.push(prof);
            }
            Err(err) => eprintln!("warning: {}: {err}", p.display()),
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

pub fn load_manifest(repo: &Path, prof: &Profile) -> Option<Manifest> {
    let rel = prof.manifest.as_ref()?;
    let text = std::fs::read_to_string(repo.join(rel)).ok()?;
    serde_json::from_str(&text).ok()
}

/// How well a folder matches a manifest, using sizes only (cheap: nothing large is read).
/// Returns (files present with the right size, files listed).
pub fn size_match(root: &Path, m: &Manifest) -> (usize, usize) {
    let mut ok = 0;
    for (name, f) in &m.files {
        if let Some(p) = crate::title::find_ci(root, name) {
            if std::fs::metadata(&p).map(|md| md.len() == f.size).unwrap_or(false) {
                ok += 1;
            }
        }
    }
    (ok, m.files.len())
}

/// The profile whose manifest best matches the folder; at least half the files must match.
pub fn detect<'a>(repo: &Path, root: &Path, profiles: &'a [Profile]) -> Option<(&'a Profile, usize, usize)> {
    let mut best: Option<(&Profile, usize, usize)> = None;
    for p in profiles {
        let Some(m) = load_manifest(repo, p) else { continue };
        let (ok, total) = size_match(root, &m);
        if total > 0 && ok * 2 >= total && best.map_or(true, |b| ok > b.1) {
            best = Some((p, ok, total));
        }
    }
    best
}

#[derive(Debug, Default, Serialize)]
pub struct VerifyReport {
    pub checked: usize,
    pub ok: usize,
    pub missing: Vec<String>,
    pub wrong_size: Vec<String>,
    pub wrong_hash: Vec<String>,
    pub hashed: usize,
}

fn sha256_file(p: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Sizes for every file; SHA-256 for files up to `hash_limit` bytes (u64::MAX = all).
pub fn verify(root: &Path, m: &Manifest, hash_limit: u64) -> VerifyReport {
    let mut r = VerifyReport::default();
    for (name, f) in &m.files {
        r.checked += 1;
        let Some(p) = crate::title::find_ci(root, name) else {
            r.missing.push(name.clone());
            continue;
        };
        let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(u64::MAX);
        if size != f.size {
            r.wrong_size.push(format!("{name} ({size} != {})", f.size));
            continue;
        }
        if let Some(want) = &f.sha256 {
            if size <= hash_limit {
                r.hashed += 1;
                match sha256_file(&p) {
                    Ok(got) if got.eq_ignore_ascii_case(want) => {}
                    _ => {
                        r.wrong_hash.push(name.clone());
                        continue;
                    }
                }
            }
        }
        r.ok += 1;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_sizes_and_hashes() {
        let dir = std::env::temp_dir().join(format!("xsr-verify-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("a.bin"), b"abc").unwrap();
        std::fs::write(dir.join("sub").join("B.dat"), b"12345").unwrap();
        let m: Manifest = serde_json::from_str(
            r#"{"files":{
                "a.bin":{"size":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
                "sub/b.dat":{"size":5,"sha256":"00"},
                "gone.pak":{"size":9}}}"#,
        )
        .unwrap();
        let r = verify(&dir, &m, u64::MAX);
        assert_eq!(r.ok, 1);
        assert_eq!(r.wrong_hash, vec!["sub/b.dat".to_string()]);
        assert_eq!(r.missing, vec!["gone.pak".to_string()]);
        assert_eq!(size_match(&dir, &m), (2, 3));
        std::fs::remove_dir_all(&dir).ok();
    }
}
