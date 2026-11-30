//! Decides, for every DLL and function a title imports, what will answer it outside the
//! runtime: a DLL the title ships, the host's Windows DLL or an API set. Whatever none of
//! them answers is written down: those are the console libraries the runtime (runtime/,
//! crate victory-hle) has to answer with its built-in modules.

use crate::title::{find_ci, Import};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use tombox_pe::directories::parse_exports;
use tombox_pe::PeFile;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum Provider {
    Title(PathBuf),
    Host(PathBuf),
    ApiSet,
    Missing,
}

#[derive(Debug, Clone, Serialize)]
pub struct DllResolution {
    pub dll: String,
    pub provider: Provider,
    pub functions: usize,
    pub missing_functions: Vec<String>,
}

#[derive(Debug, Default, Clone)]
struct Exports {
    names: HashSet<String>,
    ordinals: HashSet<u32>,
}

fn read_exports(p: &Path) -> Option<Exports> {
    let data = std::fs::read(p).ok()?;
    let pe = PeFile::parse(&data).ok()?;
    let mut notes = Vec::new();
    let t = parse_exports(&pe, &mut notes)?;
    let mut e = Exports::default();
    for (n, o) in t.named {
        e.names.insert(n);
        e.ordinals.insert(o);
    }
    e.ordinals.extend(t.unnamed_ordinals);
    for (n, _) in t.forwarders {
        e.names.insert(n);
    }
    Some(e)
}

pub struct Resolver {
    system32: PathBuf,
    cache: HashMap<PathBuf, Option<Exports>>,
}

impl Resolver {
    pub fn new() -> Self {
        let root = std::env::var_os("SystemRoot").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        Resolver { system32: root.join("System32"), cache: HashMap::new() }
    }

    fn exports(&mut self, p: &Path) -> Option<&Exports> {
        if !self.cache.contains_key(p) {
            let e = read_exports(p);
            self.cache.insert(p.to_path_buf(), e);
        }
        self.cache.get(p).and_then(|e| e.as_ref())
    }

    fn provider(&self, title_root: &Path, dll: &str) -> Provider {
        let low = dll.to_ascii_lowercase();
        let host = self.system32.join(dll);
        if let Some(p) = find_ci(title_root, dll).filter(|p| p.is_file()) {
            return Provider::Title(p);
        }
        if low.starts_with("api-ms-") || low.starts_with("ext-ms-") {
            return Provider::ApiSet;
        }
        if host.is_file() {
            return Provider::Host(host);
        }
        Provider::Missing
    }

    pub fn resolve(&mut self, title_root: &Path, imports: &[Import]) -> Vec<DllResolution> {
        let mut out = Vec::new();
        for imp in imports {
            let provider = self.provider(title_root, &imp.dll);
            let missing_functions = match &provider {
                Provider::Missing => imp.functions.clone(),
                Provider::ApiSet => Vec::new(),
                Provider::Title(p) | Provider::Host(p) => {
                    let p = p.clone();
                    match self.exports(&p) {
                        None => imp.functions.clone(),
                        Some(ex) => imp
                            .functions
                            .iter()
                            .filter(|f| match f.strip_prefix('#').and_then(|o| o.parse::<u32>().ok()) {
                                Some(o) => !ex.ordinals.contains(&o),
                                None => !ex.names.contains(*f),
                            })
                            .cloned()
                            .collect(),
                    }
                }
            };
            out.push(DllResolution { dll: imp.dll.clone(), provider, functions: imp.functions.len(), missing_functions });
        }
        out
    }
}

/// `dll!function` lines, sorted, for the missing-import queue file.
pub fn missing_lines(res: &[DllResolution]) -> Vec<String> {
    let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for r in res {
        for f in &r.missing_functions {
            by.entry(r.dll.to_ascii_lowercase()).or_default().push(f.clone());
        }
    }
    let mut out = Vec::new();
    for (d, mut fs) in by {
        fs.sort();
        fs.dedup();
        for f in fs {
            out.push(format!("{d}!{f}"));
        }
    }
    out
}
