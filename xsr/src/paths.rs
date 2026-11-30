//! Where things are: the repository, the build outputs and the runtime.

use std::path::{Path, PathBuf};

pub struct Paths {
    pub repo: PathBuf,
}

fn is_repo(p: &Path) -> bool {
    p.join("runtime").join("Cargo.toml").is_file() && p.join("xsr").join("Cargo.toml").is_file()
}

impl Paths {
    pub fn discover() -> Paths {
        let repo = std::env::var_os("XSR_ROOT")
            .map(PathBuf::from)
            .or_else(|| {
                let exe = std::env::current_exe().ok()?;
                exe.ancestors().find(|a| is_repo(a)).map(Path::to_path_buf)
            })
            .or_else(|| {
                let cwd = std::env::current_dir().ok()?;
                cwd.ancestors().find(|a| is_repo(a)).map(Path::to_path_buf)
            })
            .unwrap_or_else(|| PathBuf::from("."));
        Paths { repo }
    }

    /// xsr_host.dll and what it loads (build.py host).
    pub fn host_dir(&self) -> PathBuf {
        std::env::var_os("XSR_HOST").map(PathBuf::from).unwrap_or_else(|| self.repo.join("build").join("host"))
    }

    /// The runtime of runtime/ (build.py victory; XSR_VICTORY names another build).
    pub fn victory(&self) -> Option<PathBuf> {
        let p = std::env::var_os("XSR_VICTORY").map(PathBuf::from).unwrap_or_else(|| self.repo.join("build").join("victory").join("victory.exe"));
        p.is_file().then_some(p)
    }
}

/// A path as a Windows program is given it: unchanged on Windows; under Wine the Z: drive is the
/// whole file system, so /home/a/b is Z:\home\a\b.
pub fn win_path(p: &Path) -> std::ffi::OsString {
    if cfg!(windows) {
        return p.as_os_str().to_os_string();
    }
    let abs = std::fs::canonicalize(p).unwrap_or_else(|_| std::env::current_dir().map(|d| d.join(p)).unwrap_or_else(|_| p.to_path_buf()));
    format!("Z:{}", abs.to_string_lossy().replace('/', "\\")).into()
}

/// Starts a Windows program: directly on Windows, through Wine elsewhere (XSR_WINE names the
/// Wine to use, for example the one of a Proton install).
pub fn win_command(exe: &Path) -> std::process::Command {
    if cfg!(windows) {
        return std::process::Command::new(exe);
    }
    let mut c = std::process::Command::new(std::env::var_os("XSR_WINE").unwrap_or_else(|| "wine".into()));
    c.arg(exe);
    c
}
