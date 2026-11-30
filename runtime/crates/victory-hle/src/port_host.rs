//! `xsr_host.dll`, the PC host DLL the front end builds (`host/xsr_host.c`
//! of xseriesrecomp, from the launcher's `port_input`): every controller
//! SDL3 knows and a keyboard-and-mouse pad (`XSR_INPUT`), the sound device
//! the player chose in the launcher, and an ASIO audio interface.
//!
//! Loaded at run time, never linked: without the DLL (or with an older one
//! that lacks a function) the part that needs it says so once in the log and
//! the runtime keeps its own path. Where it is: `XSR_HOST_DLL`, else
//! `xsr_host.dll` beside `victory.exe`. SDL3.dll and gamecontrollerdb.txt are
//! looked for in the DLL's folder; the game's `input.ini` in
//! `PORT_INPUT_GAME_DIR` (the launcher's port folder).
//!
//! Change here to bind another function of the DLL; the input side is in
//! `modules::gameinput` (`port`), the sound side in `audio_out`.

/// The DLL's pad (`XsrPad` in `xsr_host.c`): sticks -1..1 with up negative,
/// triggers 0..1, buttons as `port_input.h`'s `PORT_BTN_*`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct XsrPad {
    pub connected: i32,
    pub buttons: u32,
    pub lx: f32,
    pub ly: f32,
    pub rx: f32,
    pub ry: f32,
    pub lt: f32,
    pub rt: f32,
}

const _: () = assert!(size_of::<XsrPad>() == 32);

/// The functions of the DLL we use; each `None` when this build of it lacks it.
#[allow(dead_code)] // which are used depends on the platform
pub(crate) struct Host {
    /// The DLL's folder (SDL3.dll and gamecontrollerdb.txt are there).
    pub dir: std::path::PathBuf,
    /// `xsr_input_start(dir)`: 1 when something will be read.
    pub input_start: Option<unsafe extern "C" fn(*const u8) -> i32>,
    /// `xsr_input_poll(out)`: 1 when a pad should be plugged in.
    pub input_poll: Option<unsafe extern "C" fn(*mut XsrPad) -> i32>,
    /// `xsr_input_rumble(low, high)`, 0..1 each; any thread.
    pub input_rumble: Option<unsafe extern "C" fn(f32, f32)>,
    /// `xsr_input_pause(1)`: the keyboard and mouse pad reads nothing (our
    /// F1 menu has the keyboard); `0` gives it back. Any thread.
    pub input_pause: Option<unsafe extern "C" fn(i32)>,
    /// `xsr_audio_output()`: the chosen output's name, UTF-8, "" for the system's default.
    pub audio_output: Option<unsafe extern "C" fn() -> *const u8>,
    /// `xsr_audio_endpoint()`: its endpoint id (UTF-16, NUL-terminated), NULL
    /// for the default or when it is not connected. Uses COM on the calling
    /// thread: called from a thread of ours.
    pub audio_endpoint: Option<unsafe extern "C" fn() -> *const u16>,
    /// `xsr_asio_start()`: 1 when the interface chosen in `[asio]` runs.
    pub asio_start: Option<unsafe extern "C" fn() -> i32>,
    /// `xsr_asio_has(PORT_ASIO_*)`.
    pub asio_has: Option<unsafe extern "C" fn(i32) -> i32>,
    /// `xsr_asio_write_s16(pcm, frames, channels, rate)`: frames taken.
    pub asio_write_s16: Option<unsafe extern "C" fn(*const i16, i32, i32, i32) -> i32>,
    /// `xsr_asio_stop()`.
    pub asio_stop: Option<unsafe extern "C" fn()>,
}

/// Where the DLL is: `XSR_HOST_DLL`, else beside our executable.
pub(crate) fn dll_path(
    var: Option<std::ffi::OsString>,
    exe: Option<std::path::PathBuf>,
) -> Option<std::path::PathBuf> {
    match var.filter(|v| !v.is_empty()) {
        Some(v) => Some(v.into()),
        None => exe.and_then(|e| Some(e.parent()?.join("xsr_host.dll"))),
    }
}

/// The DLL, loaded on the first call; `None` (said once) when it is not there.
pub(crate) fn get() -> Option<&'static Host> {
    static HOST: std::sync::OnceLock<Option<Host>> = std::sync::OnceLock::new();
    HOST.get_or_init(|| {
        let path = dll_path(std::env::var_os("XSR_HOST_DLL"), std::env::current_exe().ok())?;
        let host = imp::load(&path);
        match &host {
            Some(_) => tracing::info!(dll = %path.display(), "host DLL loaded"),
            None => tracing::info!(dll = %path.display(), "host DLL not found or not loadable: controllers and sound go the runtime's own way"),
        }
        host
    })
    .as_ref()
}

#[cfg(windows)]
mod imp {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
        LoadLibraryExW,
    };

    use super::Host;

    pub(super) fn load(path: &Path) -> Option<Host> {
        // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR takes a full path only.
        let path = std::path::absolute(path).ok()?;
        if !path.is_file() {
            return None;
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // Its own folder first for what it loads (SDL3.dll is loaded by full path anyway).
        // SAFETY: a NUL-terminated path; the DLL is ours, built by the front end.
        let module = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        };
        if module.is_null() {
            return None;
        }
        macro_rules! bind {
            ($name:literal) => {{
                // SAFETY: a NUL-terminated name on a loaded module; the
                // signature is the one `xsr_host.c` declares for that name.
                unsafe {
                    GetProcAddress(module, concat!($name, "\0").as_ptr())
                        .map(|f| std::mem::transmute(f))
                }
            }};
        }
        Some(Host {
            dir: path.parent().map(Path::to_path_buf).unwrap_or_default(),
            input_start: bind!("xsr_input_start"),
            input_poll: bind!("xsr_input_poll"),
            input_rumble: bind!("xsr_input_rumble"),
            input_pause: bind!("xsr_input_pause"),
            audio_output: bind!("xsr_audio_output"),
            audio_endpoint: bind!("xsr_audio_endpoint"),
            asio_start: bind!("xsr_asio_start"),
            asio_has: bind!("xsr_asio_has"),
            asio_write_s16: bind!("xsr_asio_write_s16"),
            asio_stop: bind!("xsr_asio_stop"),
        })
    }
}

#[cfg(not(windows))]
mod imp {
    pub(super) fn load(_: &std::path::Path) -> Option<super::Host> {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn the_dll_is_beside_the_runtime_unless_named() {
        let exe = Some(PathBuf::from("C:/r/victory.exe"));
        assert_eq!(
            dll_path(None, exe.clone()),
            Some(PathBuf::from("C:/r/xsr_host.dll"))
        );
        assert_eq!(
            dll_path(Some("".into()), exe.clone()),
            Some(PathBuf::from("C:/r/xsr_host.dll"))
        );
        assert_eq!(
            dll_path(Some("D:/h/x.dll".into()), exe),
            Some(PathBuf::from("D:/h/x.dll"))
        );
        assert_eq!(dll_path(None, None), None);
    }

    /// With `XSR_HOST_DLL_TEST` naming a built `xsr_host.dll` (`python build.py host`
    /// in xseriesrecomp): every function binds. Without it, nothing to check.
    #[test]
    fn a_built_dll_binds_every_function() {
        let Some(path) = std::env::var_os("XSR_HOST_DLL_TEST") else {
            return;
        };
        let h = imp::load(std::path::Path::new(&path)).expect("the DLL loads");
        let bound = [
            h.input_start.is_some(),
            h.input_poll.is_some(),
            h.input_rumble.is_some(),
            h.input_pause.is_some(),
            h.audio_output.is_some(),
            h.audio_endpoint.is_some(),
            h.asio_start.is_some(),
            h.asio_has.is_some(),
            h.asio_write_s16.is_some(),
            h.asio_stop.is_some(),
        ];
        assert_eq!(bound, [true; 10]);
        assert!(h.dir.join("xsr_host.dll").is_file());
    }

    #[test]
    fn a_missing_dll_is_none() {
        assert!(imp::load(std::path::Path::new("C:/nowhere/xsr_host.dll")).is_none());
    }
}
