//! Containers of a corpus folder (`.cdxil` files) and their compute programs.

use std::path::{Path, PathBuf};

use victory_shader::{Container, FourCC, HwStage, NativeProgram, native_programs};

/// The `.cdxil` files of `dir`, sorted.
pub fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map(|d| d.filter_map(Result::ok).map(|e| e.path()).collect())
        .unwrap_or_default();
    files.retain(|p: &PathBuf| p.extension().is_some_and(|e| e == "cdxil"));
    files.sort();
    files
}

/// The 16 hex digits before the extension: the program's digest in the card profile.
pub fn digest(file: &Path) -> String {
    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    stem.rsplit('.').next().unwrap_or("").to_string()
}

/// The program of a container the translators take (vertex, pixel, compute or mesh).
pub fn program(bytes: &[u8]) -> Option<NativeProgram> {
    let c = Container::parse(bytes).ok()?;
    let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
    native_programs(dxil.data)
        .ok()?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
}
