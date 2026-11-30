//! The game's sound on the PC: the output device the player chose in the
//! launcher, the volume, and an ASIO audio interface.
//!
//! The title reaches the host's audio two ways, both passed through to
//! Windows (`host.rs`): XAudio2 (`xaudio2_9.dll`) and WASAPI through COM
//! (`CoCreateInstance` of the MMDevice enumerator, the way the title's
//! sound middleware opens its output). [`import`] binds those imports to
//! ours when something is asked for, and ours hook the objects they return:
//!
//! * the device: `IXAudio2::CreateMasteringVoice` with no device id gets the
//!   chosen endpoint's id; `IMMDeviceEnumerator::GetDefaultAudioEndpoint`
//!   for output gives `GetDevice(<that id>)`. A device that is gone or fails
//!   falls back to the system default, with a log line.
//! * the volume (`VICTORY_VOLUME`, 0 to 100 %): the mastering voice's
//!   `SetVolume` (the title's own volume is multiplied by ours); on WASAPI the
//!   samples of each buffer at `IAudioRenderClient::ReleaseBuffer` (float,
//!   16-bit and 32-bit formats).
//! * ASIO: when the launcher's `[asio]` section names a driver with its
//!   output on, the host DLL opens it (`xsr_asio_start`) and the game's final
//!   mix goes there (`xsr_asio_write_s16`) instead of the device: on WASAPI
//!   each buffer is copied out at `ReleaseBuffer` and handed on marked silent;
//!   on XAudio2 an effect of ours ([`hooks`]' `Tap`, an XAPO) at the end of
//!   the mastering voice's effect chain copies each block out and clears it.
//!   One stream has the interface ([`claim`]): the first to play, and a
//!   WASAPI stream over XAudio2's mix; the other keeps the device. A driver that does not start, or stops taking sound,
//!   leaves the device playing as before. (The microphone and instrument
//!   inputs of the interface are not read: the title has no capture path.)
//!
//! The chosen device comes from `xsr_host.dll` (`crate::port_host`,
//! `[audio] output=` of the launcher's `input.ini`). Without the DLL and
//! without `VICTORY_VOLUME` nothing is bound: the title talks to Windows as
//! before. Hooks patch one slot of the object's function table in place and
//! act only on the objects the title created through us ([`TRACKED`]);
//! everyone else sharing that table (XAudio2's own WASAPI client, say) goes
//! straight to the original.
//!
//! Change here for another audio path of the title or another hooked method.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::OnceLock;

use victory_pe::ImportSymbol;

/// The volume asked for: `VICTORY_VOLUME` in percent (0 to 100); `None` for
/// full volume or a value that is not one (said why).
pub(crate) fn volume_from(spec: Option<&str>) -> Option<f32> {
    let spec = spec?.trim();
    if spec.is_empty() {
        return None;
    }
    match spec
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && (0.0..=100.0).contains(v))
    {
        Some(v) if v >= 100.0 => None,
        Some(v) => Some(v / 100.0),
        None => {
            tracing::warn!(
                spec,
                "VICTORY_VOLUME: expected a percentage from 0 to 100; full volume"
            );
            None
        }
    }
}

/// The kinds of samples we can change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Samples {
    F32,
    I16,
    I32,
    /// Another format: left as it is.
    Other,
}

/// What a stream carries, from its `WAVEFORMATEX(TENSIBLE)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Format {
    pub samples: Samples,
    pub channels: u16,
    pub rate: u32,
    /// Bytes of one frame (all channels).
    pub block: u16,
}

/// Reads a `WAVEFORMATEX`, or `WAVEFORMATEXTENSIBLE` (tag 0xFFFE, sub-format's first word 1 PCM, 3 float).
pub(crate) fn parse_format(bytes: &[u8]) -> Option<Format> {
    let u16_at = |at: usize| Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    let (tag, channels, rate, block, bits) =
        (u16_at(0)?, u16_at(2)?, u32_at(4)?, u16_at(12)?, u16_at(14)?);
    let kind = if tag == 0xFFFE && u16_at(16)? >= 22 {
        u32_at(24)? as u16
    } else {
        tag
    };
    let samples = match (kind, bits) {
        (3, 32) => Samples::F32,
        (1, 16) => Samples::I16,
        (1, 32) => Samples::I32,
        _ => Samples::Other,
    };
    (channels > 0 && block > 0).then_some(Format {
        samples,
        channels,
        rate,
        block,
    })
}

/// Multiplies `frames` frames at `data` by `k`.
///
/// # Safety
/// `data` holds `frames` frames of `format`, and is writable.
pub(crate) unsafe fn scale(format: &Format, data: *mut u8, frames: u32, k: f32) {
    let n = frames as usize * usize::from(format.channels);
    if data.is_null() || n == 0 {
        return;
    }
    // SAFETY: the caller's buffer; WASAPI buffers are aligned for their samples.
    unsafe {
        match format.samples {
            Samples::F32 => std::slice::from_raw_parts_mut(data.cast::<f32>(), n)
                .iter_mut()
                .for_each(|s| *s *= k),
            Samples::I16 => std::slice::from_raw_parts_mut(data.cast::<i16>(), n)
                .iter_mut()
                .for_each(|s| *s = (f32::from(*s) * k) as i16),
            Samples::I32 => std::slice::from_raw_parts_mut(data.cast::<i32>(), n)
                .iter_mut()
                .for_each(|s| *s = (*s as f64 * f64::from(k)) as i32),
            Samples::Other => {}
        }
    }
}

/// What the player asked for, read once (at the first import we are asked about).
struct Config {
    /// `VICTORY_VOLUME` as a factor, `None` for full volume.
    volume: Option<f32>,
    /// The chosen output's endpoint id, NUL-terminated.
    endpoint: Option<Vec<u16>>,
    /// The ASIO interface's output runs ([`asio`]).
    asio: bool,
}

impl Config {
    fn wanted(&self) -> bool {
        self.volume.is_some() || self.endpoint.is_some() || self.asio
    }
}

fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let volume = volume_from(std::env::var("VICTORY_VOLUME").ok().as_deref());
        let endpoint = endpoint();
        if let Some(v) = volume {
            tracing::info!(percent = v * 100.0, "sound: volume (VICTORY_VOLUME)");
        }
        Config {
            volume,
            endpoint,
            asio: asio(),
        }
    })
}

/// `port_input.h`'s `PORT_ASIO_OUTPUT`: the game's sound through the interface.
const ASIO_OUTPUT: i32 = 3;

/// Opens the ASIO interface of the launcher's `[asio]` section through the
/// host DLL: true when its output runs. One that runs without its output on
/// (inputs only) is closed again, as nothing here reads inputs.
fn asio() -> bool {
    let Some(host) = crate::port_host::get() else {
        return false;
    };
    let (Some(start), Some(has), Some(_)) = (host.asio_start, host.asio_has, host.asio_write_s16)
    else {
        return false;
    };
    // SAFETY: plain calls; the DLL opens the driver on a thread of its own.
    if unsafe { start() } == 0 {
        return false;
    }
    // SAFETY: as above.
    if unsafe { has(ASIO_OUTPUT) } != 0 {
        tracing::info!("sound: the game's mix goes to the ASIO interface chosen in the launcher");
        return true;
    }
    tracing::info!("sound: the ASIO interface runs with its output off; the game keeps its device");
    if let Some(stop) = host.asio_stop {
        // SAFETY: as above.
        unsafe { stop() };
    }
    false
}

/// Which stream claims the interface: a WASAPI stream (where the title's
/// sound middleware mixes the game) over XAudio2's mix.
const RANK_XAUDIO2: u8 = 1;
const RANK_WASAPI: u8 = 2;

/// Who plays through the ASIO interface: 0 nobody yet, else the stream (a
/// WASAPI render client or our XAudio2 effect). A stream of a higher rank
/// takes it over (the other goes back to its device). True for the one that has it.
fn claim(owner: usize, rank: u8) -> bool {
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
    static OWNER: AtomicUsize = AtomicUsize::new(0);
    static OWNER_RANK: AtomicU8 = AtomicU8::new(0);
    loop {
        let current = OWNER.load(Ordering::Acquire);
        if current == owner {
            return true;
        }
        if current != 0 && rank <= OWNER_RANK.load(Ordering::Acquire) {
            return false;
        }
        if OWNER
            .compare_exchange(current, owner, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            OWNER_RANK.store(rank, Ordering::Release);
            tracing::info!(rank, "sound: the ASIO interface plays this stream");
            return true;
        }
    }
}

/// Frames of 16-bit stereo (or mono) from `frames` frames of `format` at
/// `data`, a chunk at a time, for `out` (which returns the frames it took).
/// The first two channels are kept. Returns the frames taken.
///
/// # Safety
/// `data` holds `frames` frames of `format`.
pub(crate) unsafe fn to_s16(
    format: &Format,
    data: *const u8,
    frames: u32,
    k: f32,
    mut out: impl FnMut(&[i16], usize, usize) -> i32,
) -> u32 {
    const CHUNK: usize = 512;
    let channels = usize::from(format.channels);
    let keep = channels.min(2);
    let mut pcm = [0_i16; CHUNK * 2];
    let mut taken = 0_u32;
    let mut at = 0_usize;
    let total = frames as usize;
    while at < total {
        let n = (total - at).min(CHUNK);
        for f in 0..n {
            for c in 0..keep {
                let i = (at + f) * channels + c;
                // SAFETY: inside the caller's `frames` frames.
                let s = unsafe {
                    match format.samples {
                        Samples::F32 => *data.cast::<f32>().add(i) * k,
                        Samples::I16 => f32::from(*data.cast::<i16>().add(i)) / 32768.0 * k,
                        Samples::I32 => {
                            (*data.cast::<i32>().add(i) as f64 / 2_147_483_648.0) as f32 * k
                        }
                        Samples::Other => 0.0,
                    }
                };
                pcm[f * keep + c] = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            }
        }
        let took = out(&pcm[..n * keep], n, keep);
        if took <= 0 {
            break;
        }
        taken += took as u32;
        at += n;
    }
    taken
}

/// Hands `frames` frames of `format` to the ASIO interface; true when it took them all.
///
/// # Safety
/// As [`to_s16`].
unsafe fn to_asio(format: &Format, data: *const u8, frames: u32, k: f32) -> bool {
    let Some(write) = crate::port_host::get().and_then(|h| h.asio_write_s16) else {
        return false;
    };
    let rate = format.rate as i32;
    // SAFETY: the caller's buffer; the DLL copies the samples.
    let taken = unsafe {
        to_s16(format, data, frames, k, |pcm, n, ch| {
            write(pcm.as_ptr(), n as i32, ch as i32, rate)
        })
    };
    taken == frames
}

/// The output chosen in the launcher, from the host DLL: its endpoint id. On
/// a thread of ours, as the DLL starts COM on the thread that asks.
fn endpoint() -> Option<Vec<u16>> {
    let host = crate::port_host::get()?;
    let (Some(ask), name) = (host.audio_endpoint, host.audio_output) else {
        return None;
    };
    let read = move || {
        // SAFETY: the DLL returns a NUL-terminated UTF-8 name ("" for none).
        let chosen = name.map(|f| {
            unsafe { std::ffi::CStr::from_ptr(f().cast()) }
                .to_string_lossy()
                .into_owned()
        });
        // SAFETY: NULL, or a NUL-terminated UTF-16 id in the DLL's static buffer.
        let id = unsafe { ask() };
        let id = (!id.is_null()).then(|| {
            // SAFETY: NUL-terminated (the DLL keeps at most 255 characters).
            let len = (0..1024)
                .take_while(|&i| unsafe { *id.add(i) } != 0)
                .count();
            // SAFETY: `len` characters were just read.
            let mut v = unsafe { std::slice::from_raw_parts(id, len) }.to_vec();
            v.push(0);
            v
        });
        (chosen.unwrap_or_default(), id)
    };
    let (chosen, id) = std::thread::Builder::new()
        .name("victory-audio-device".into())
        .spawn(read)
        .ok()?
        .join()
        .ok()?;
    match (&id, chosen.is_empty()) {
        (Some(_), _) => tracing::info!(device = chosen, "sound: the output chosen in the launcher"),
        (None, false) => tracing::info!(
            device = chosen,
            "sound: the output chosen in the launcher is not connected; the system's default"
        ),
        (None, true) => {}
    }
    id
}

/// What the title's import of `symbol` from `dll`, which the host has at
/// `address`, is bound to: ours for the calls that open sound outputs when
/// something is asked for, else the host's.
pub(crate) fn import(dll: &str, symbol: &ImportSymbol, address: usize) -> usize {
    #[cfg(windows)]
    {
        let which = match symbol {
            ImportSymbol::Name { name, .. } => hooks::by_name(name),
            ImportSymbol::Ordinal(1) if dll.eq_ignore_ascii_case("xaudio2_9.dll") => {
                hooks::by_name("XAudio2Create")
            }
            ImportSymbol::Ordinal(_) => None,
        };
        if let Some((slot, ours)) = which
            && config().wanted()
        {
            hooks::REAL[slot].store(address, std::sync::atomic::Ordering::Relaxed);
            return ours;
        }
    }
    let _ = (dll, symbol);
    address
}

#[cfg(windows)]
mod hooks {
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{LazyLock, Mutex, MutexGuard};

    use windows_sys::Win32::System::Memory::{
        PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualProtect,
    };

    use super::{Format, config, parse_format, scale};

    type HRESULT = i32;
    type Ptr = *mut c_void;
    const S_OK: HRESULT = 0;

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) struct Guid(u32, u16, u16, [u8; 8]);

    const CLSID_MMDEVICE_ENUMERATOR: Guid = Guid(
        0xBCDE0395,
        0xE52F,
        0x467C,
        [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
    );
    const IID_AUDIO_CLIENT: [Guid; 3] = [
        Guid(
            0x1CB9AD4C,
            0xDBFA,
            0x4C32,
            [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
        ),
        Guid(
            0x726778CD,
            0xF60A,
            0x4EDA,
            [0x82, 0xDE, 0xE4, 0x76, 0x10, 0xCD, 0x78, 0xAA],
        ),
        Guid(
            0x7ED4EE07,
            0x8E67,
            0x4CD4,
            [0x8C, 0x1A, 0x2B, 0x7A, 0x59, 0x87, 0xAD, 0x42],
        ),
    ];
    const IID_AUDIO_RENDER_CLIENT: Guid = Guid(
        0xF294ACFC,
        0x3146,
        0x4483,
        [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
    );

    /// Function-table slots.
    const ENUM_GET_DEFAULT: usize = 4; // IMMDeviceEnumerator::GetDefaultAudioEndpoint
    const ENUM_GET_DEVICE: usize = 5; // IMMDeviceEnumerator::GetDevice
    const DEVICE_ACTIVATE: usize = 3; // IMMDevice::Activate
    const CLIENT_INITIALIZE: usize = 3; // IAudioClient::Initialize
    const CLIENT_GET_SERVICE: usize = 14; // IAudioClient::GetService
    const RENDER_GET_BUFFER: usize = 3; // IAudioRenderClient::GetBuffer
    const RENDER_RELEASE_BUFFER: usize = 4; // IAudioRenderClient::ReleaseBuffer
    const XAUDIO2_CREATE_MASTERING_VOICE: usize = 7; // IXAudio2::CreateMasteringVoice
    const VOICE_SET_VOLUME: usize = 12; // IXAudio2Voice::SetVolume
    const VOICE_GET_VOLUME: usize = 13; // IXAudio2Voice::GetVolume
    const E_RENDER: i32 = 0; // EDataFlow eRender

    /// The host's functions we stand in front of (`super::import`).
    pub(super) static REAL: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

    pub(super) fn by_name(name: &str) -> Option<(usize, usize)> {
        Some(match name {
            "CoCreateInstance" => (0, co_create_instance as *const () as usize),
            "XAudio2Create" => (1, xaudio2_create as *const () as usize),
            "XAudio2CreateWithVersionInfo" => {
                (2, xaudio2_create_with_version as *const () as usize)
            }
            _ => return None,
        })
    }

    fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The objects the title opened through us (others sharing a hooked table pass straight through).
    pub(super) static TRACKED: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(Default::default);
    /// The original function of each patched (table, slot).
    static ORIGINALS: LazyLock<Mutex<HashMap<(usize, usize), usize>>> =
        LazyLock::new(Default::default);
    /// Each tracked audio client's format, from `Initialize`.
    static CLIENTS: LazyLock<Mutex<HashMap<usize, Format>>> = LazyLock::new(Default::default);
    /// Each tracked render client: its stream's format and the buffer `GetBuffer` gave last.
    static RENDERS: LazyLock<Mutex<HashMap<usize, (Format, usize)>>> =
        LazyLock::new(Default::default);

    fn tracked(object: Ptr) -> bool {
        lock(&TRACKED).contains(&(object as usize))
    }

    fn track(object: Ptr) {
        lock(&TRACKED).insert(object as usize);
    }

    fn table(object: Ptr) -> *mut usize {
        // SAFETY: a COM / C++ object starts with its function table.
        unsafe { *(object as *const *mut usize) }
    }

    /// Puts `ours` in `slot` of `object`'s function table (once per table),
    /// keeping the original for [`original`].
    ///
    /// # Safety
    /// `object` is a live object whose table has `slot`, and `ours` has that slot's signature.
    pub(super) unsafe fn hook(object: Ptr, slot: usize, ours: usize) {
        let table = table(object);
        let mut originals = lock(&ORIGINALS);
        if originals.contains_key(&(table as usize, slot)) {
            return;
        }
        // SAFETY: the slot is in the table (the caller's word).
        let entry = unsafe { table.add(slot) };
        // SAFETY: as above.
        let original = unsafe { entry.read() };
        if original == ours {
            return;
        }
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        // SAFETY: one pointer of a table in a loaded module (or ours, in tests); put back after.
        unsafe {
            if VirtualProtect(entry.cast(), 8, PAGE_READWRITE, &mut old) == 0 {
                tracing::warn!(
                    slot,
                    "sound: a function table could not be changed; that call is not followed"
                );
                return;
            }
            // Pointer-sized and aligned: another thread sees the old or the new one.
            std::ptr::write_volatile(entry, ours);
            VirtualProtect(entry.cast(), 8, old, &mut old);
        }
        originals.insert((table as usize, slot), original);
    }

    /// The function that was in `slot` of `this`'s table before [`hook`].
    ///
    /// # Safety
    /// `F` is the slot's signature.
    pub(super) unsafe fn original<F: Copy>(this: Ptr, slot: usize) -> F {
        let table = table(this) as usize;
        let f = lock(&ORIGINALS).get(&(table, slot)).copied();
        let f = match f {
            Some(f) => f,
            // A table we never patched: its own entry is the original.
            // SAFETY: the slot is in the table.
            None => unsafe { (table as *const usize).add(slot).read() },
        };
        // SAFETY: a function of that signature (the caller's word).
        unsafe { std::mem::transmute_copy(&f) }
    }

    fn real<F: Copy>(which: usize) -> F {
        let f = REAL[which].load(Ordering::Relaxed);
        assert_ne!(f, 0, "a sound import ran before it was bound");
        // SAFETY: `import` stored the host's function of that signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    // ---------------------------------------------------------------- WASAPI

    type CoCreate = extern "system" fn(*const Guid, Ptr, u32, *const Guid, *mut Ptr) -> HRESULT;

    extern "system" fn co_create_instance(
        clsid: *const Guid,
        outer: Ptr,
        context: u32,
        iid: *const Guid,
        out: *mut Ptr,
    ) -> HRESULT {
        let hr = real::<CoCreate>(0)(clsid, outer, context, iid, out);
        // SAFETY: the title's class id; `out` is set on success.
        if hr == S_OK
            && !clsid.is_null()
            && unsafe { *clsid } == CLSID_MMDEVICE_ENUMERATOR
            && !out.is_null()
        {
            let enumerator = unsafe { *out };
            if !enumerator.is_null() {
                track(enumerator);
                // SAFETY: an IMMDeviceEnumerator (an IUnknown asked for it is the same object).
                unsafe {
                    hook(
                        enumerator,
                        ENUM_GET_DEFAULT,
                        enum_get_default as *const () as usize,
                    );
                    hook(
                        enumerator,
                        ENUM_GET_DEVICE,
                        enum_get_device as *const () as usize,
                    );
                }
            }
        }
        hr
    }

    type GetDefault = extern "system" fn(Ptr, i32, i32, *mut Ptr) -> HRESULT;
    type GetDevice = extern "system" fn(Ptr, *const u16, *mut Ptr) -> HRESULT;

    extern "system" fn enum_get_default(this: Ptr, flow: i32, role: i32, out: *mut Ptr) -> HRESULT {
        if tracked(this) && flow == E_RENDER && !out.is_null() {
            if let Some(id) = &config().endpoint {
                let hr = (unsafe { original::<GetDevice>(this, ENUM_GET_DEVICE) })(
                    this,
                    id.as_ptr(),
                    out,
                );
                if hr == S_OK {
                    // SAFETY: set on success.
                    follow_device(unsafe { *out });
                    return hr;
                }
                tracing::warn!(
                    hr = format_args!("{hr:#x}"),
                    "sound: the chosen output did not open; the system's default"
                );
            }
            let hr =
                (unsafe { original::<GetDefault>(this, ENUM_GET_DEFAULT) })(this, flow, role, out);
            if hr == S_OK {
                follow_device(unsafe { *out });
            }
            return hr;
        }
        (unsafe { original::<GetDefault>(this, ENUM_GET_DEFAULT) })(this, flow, role, out)
    }

    extern "system" fn enum_get_device(this: Ptr, id: *const u16, out: *mut Ptr) -> HRESULT {
        let hr = (unsafe { original::<GetDevice>(this, ENUM_GET_DEVICE) })(this, id, out);
        if hr == S_OK && tracked(this) && !out.is_null() {
            follow_device(unsafe { *out });
        }
        hr
    }

    /// A device the title got: its audio clients are followed when something is done to their samples.
    fn follow_device(device: Ptr) {
        if device.is_null() || !super::samples_wanted() {
            return;
        }
        track(device);
        // SAFETY: an IMMDevice.
        unsafe {
            hook(
                device,
                DEVICE_ACTIVATE,
                device_activate as *const () as usize,
            )
        };
    }

    type Activate = extern "system" fn(Ptr, *const Guid, u32, Ptr, *mut Ptr) -> HRESULT;

    extern "system" fn device_activate(
        this: Ptr,
        iid: *const Guid,
        context: u32,
        params: Ptr,
        out: *mut Ptr,
    ) -> HRESULT {
        let hr = (unsafe { original::<Activate>(this, DEVICE_ACTIVATE) })(
            this, iid, context, params, out,
        );
        if hr == S_OK
            && tracked(this)
            && !iid.is_null()
            && !out.is_null()
            && IID_AUDIO_CLIENT.contains(unsafe { &*iid })
        {
            let client = unsafe { *out };
            if !client.is_null() {
                track(client);
                // SAFETY: an IAudioClient (or a later version, which starts with it).
                unsafe {
                    hook(
                        client,
                        CLIENT_INITIALIZE,
                        client_initialize as *const () as usize,
                    );
                    hook(
                        client,
                        CLIENT_GET_SERVICE,
                        client_get_service as *const () as usize,
                    );
                }
            }
        }
        hr
    }

    type Initialize =
        extern "system" fn(Ptr, i32, u32, i64, i64, *const u8, *const Guid) -> HRESULT;

    extern "system" fn client_initialize(
        this: Ptr,
        share: i32,
        flags: u32,
        duration: i64,
        period: i64,
        format: *const u8,
        session: *const Guid,
    ) -> HRESULT {
        let hr = (unsafe { original::<Initialize>(this, CLIENT_INITIALIZE) })(
            this, share, flags, duration, period, format, session,
        );
        if hr == S_OK && tracked(this) && !format.is_null() {
            // SAFETY: a WAVEFORMATEX, with cbSize more bytes after its 18.
            let parsed = unsafe {
                let extra = usize::from(u16::from_le_bytes([*format.add(16), *format.add(17)]));
                parse_format(std::slice::from_raw_parts(format, 18 + extra.min(22)))
            };
            if let Some(f) = parsed {
                tracing::info!(?f, "sound: a WASAPI stream of the title");
                lock(&CLIENTS).insert(this as usize, f);
            }
        }
        hr
    }

    type GetService = extern "system" fn(Ptr, *const Guid, *mut Ptr) -> HRESULT;

    extern "system" fn client_get_service(this: Ptr, iid: *const Guid, out: *mut Ptr) -> HRESULT {
        let hr = (unsafe { original::<GetService>(this, CLIENT_GET_SERVICE) })(this, iid, out);
        if hr == S_OK
            && !iid.is_null()
            && unsafe { *iid } == IID_AUDIO_RENDER_CLIENT
            && !out.is_null()
        {
            let format = lock(&CLIENTS).get(&(this as usize)).copied();
            let render = unsafe { *out };
            if let Some(format) = format
                && !render.is_null()
            {
                follow_render(render, format);
            }
        }
        hr
    }

    pub(super) fn follow_render(render: Ptr, format: Format) {
        lock(&RENDERS).insert(render as usize, (format, 0));
        // SAFETY: an IAudioRenderClient.
        unsafe {
            hook(
                render,
                RENDER_GET_BUFFER,
                render_get_buffer as *const () as usize,
            );
            hook(
                render,
                RENDER_RELEASE_BUFFER,
                render_release_buffer as *const () as usize,
            );
        }
    }

    type GetBuffer = extern "system" fn(Ptr, u32, *mut *mut u8) -> HRESULT;
    type ReleaseBuffer = extern "system" fn(Ptr, u32, u32) -> HRESULT;
    const SILENT: u32 = 0x2; // AUDCLNT_BUFFERFLAGS_SILENT

    extern "system" fn render_get_buffer(this: Ptr, frames: u32, data: *mut *mut u8) -> HRESULT {
        let hr = (unsafe { original::<GetBuffer>(this, RENDER_GET_BUFFER) })(this, frames, data);
        if hr == S_OK && !data.is_null() {
            if let Some(entry) = lock(&RENDERS).get_mut(&(this as usize)) {
                entry.1 = unsafe { *data } as usize;
            }
        }
        hr
    }

    extern "system" fn render_release_buffer(this: Ptr, frames: u32, flags: u32) -> HRESULT {
        let entry = lock(&RENDERS)
            .get_mut(&(this as usize))
            .map(|e| (e.0, std::mem::take(&mut e.1)));
        let mut flags = flags;
        if let Some((format, data)) = entry
            && data != 0
            && frames > 0
            && flags & SILENT == 0
        {
            let k = config().volume;
            if let Some(k) = k {
                // SAFETY: the buffer GetBuffer gave for at least `frames` frames, still the title's to fill.
                unsafe { scale(&format, data as *mut u8, frames, k) };
            }
            // The mix to the interface; the device gets silence while it takes it.
            // SAFETY: as above (already scaled).
            if config().asio
                && super::claim(this as usize, super::RANK_WASAPI)
                && unsafe { super::to_asio(&format, data as *const u8, frames, 1.0) }
            {
                flags |= SILENT;
            }
        }
        (unsafe { original::<ReleaseBuffer>(this, RENDER_RELEASE_BUFFER) })(this, frames, flags)
    }

    // ---------------------------------------------------------------- XAudio2

    type XAudio2Create = extern "system" fn(*mut Ptr, u32, u32) -> HRESULT;
    type XAudio2CreateVersion = extern "system" fn(*mut Ptr, u32, u32, u32) -> HRESULT;

    extern "system" fn xaudio2_create(out: *mut Ptr, flags: u32, processor: u32) -> HRESULT {
        let hr = real::<XAudio2Create>(1)(out, flags, processor);
        follow_xaudio2(hr, out);
        hr
    }

    extern "system" fn xaudio2_create_with_version(
        out: *mut Ptr,
        flags: u32,
        processor: u32,
        version: u32,
    ) -> HRESULT {
        let hr = real::<XAudio2CreateVersion>(2)(out, flags, processor, version);
        follow_xaudio2(hr, out);
        hr
    }

    fn follow_xaudio2(hr: HRESULT, out: *mut Ptr) {
        if hr != S_OK || out.is_null() {
            return;
        }
        let engine = unsafe { *out };
        if engine.is_null() {
            return;
        }
        track(engine);
        // SAFETY: an IXAudio2.
        unsafe {
            hook(
                engine,
                XAUDIO2_CREATE_MASTERING_VOICE,
                create_mastering_voice as *const () as usize,
            )
        };
    }

    type CreateMasteringVoice =
        extern "system" fn(Ptr, *mut Ptr, u32, u32, u32, *const u16, Ptr, i32) -> HRESULT;

    #[allow(clippy::too_many_arguments)]
    extern "system" fn create_mastering_voice(
        this: Ptr,
        out: *mut Ptr,
        channels: u32,
        rate: u32,
        flags: u32,
        device: *const u16,
        chain: Ptr,
        category: i32,
    ) -> HRESULT {
        let create =
            unsafe { original::<CreateMasteringVoice>(this, XAUDIO2_CREATE_MASTERING_VOICE) };
        if !tracked(this) {
            return create(this, out, channels, rate, flags, device, chain, category);
        }
        let chosen = config().endpoint.as_ref().filter(|_| device.is_null());
        let mut hr = create(
            this,
            out,
            channels,
            rate,
            flags,
            chosen.map_or(device, |id| id.as_ptr()),
            chain,
            category,
        );
        if hr != S_OK && chosen.is_some() {
            tracing::warn!(
                hr = format_args!("{hr:#x}"),
                "sound: XAudio2 could not open the chosen output; the system's default"
            );
            hr = create(this, out, channels, rate, flags, device, chain, category);
        }
        if hr == S_OK && !out.is_null() {
            let voice = unsafe { *out };
            if !voice.is_null() {
                tracing::info!(chosen = chosen.is_some(), "sound: XAudio2 mastering voice");
                follow_voice(voice);
                if config().asio {
                    // SAFETY: the voice just made, and the chain the title passed (or null).
                    unsafe { add_tap(voice, chain.cast()) };
                }
            }
        }
        hr
    }

    /// `XAUDIO2_EFFECT_DESCRIPTOR`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EffectDescriptor {
        effect: Ptr,
        initial_state: i32,
        output_channels: u32,
    }

    /// `XAUDIO2_EFFECT_CHAIN`.
    #[repr(C)]
    struct EffectChain {
        count: u32,
        descriptors: *const EffectDescriptor,
    }

    type GetVoiceDetails = extern "system" fn(Ptr, *mut [u32; 4]);
    type SetEffectChain = extern "system" fn(Ptr, *const EffectChain) -> HRESULT;
    const VOICE_GET_DETAILS: usize = 0; // IXAudio2Voice::GetVoiceDetails
    const VOICE_SET_EFFECT_CHAIN: usize = 2; // IXAudio2Voice::SetEffectChain

    /// Puts our tap after the title's effects on the mastering voice: its
    /// channel count is known only once the voice exists.
    ///
    /// # Safety
    /// `voice` is a mastering voice; `chain` null or the title's chain.
    unsafe fn add_tap(voice: Ptr, chain: *const EffectChain) {
        let mut details = [0_u32; 4];
        // SAFETY: the voice's own methods (slot 0 and 2; voices have no IUnknown).
        unsafe {
            original::<GetVoiceDetails>(voice, VOICE_GET_DETAILS)(voice, &mut details);
            let mut list: Vec<EffectDescriptor> = match chain.as_ref() {
                Some(c) if !c.descriptors.is_null() => {
                    std::slice::from_raw_parts(c.descriptors, c.count as usize).to_vec()
                }
                _ => Vec::new(),
            };
            list.push(EffectDescriptor {
                effect: tap::object(),
                initial_state: 1,
                output_channels: details[2],
            });
            let ours = EffectChain {
                count: list.len() as u32,
                descriptors: list.as_ptr(),
            };
            let hr = original::<SetEffectChain>(voice, VOICE_SET_EFFECT_CHAIN)(voice, &ours);
            if hr == S_OK {
                tracing::info!(
                    channels = details[2],
                    rate = details[3],
                    "sound: XAudio2's mix is tapped for the ASIO interface"
                );
            } else {
                tracing::warn!(
                    hr = format_args!("{hr:#x}"),
                    "sound: XAudio2 refused the ASIO tap; its mix stays on the device"
                );
            }
        }
    }

    type SetVolume = extern "system" fn(Ptr, f32, u32) -> HRESULT;
    type GetVolume = extern "system" fn(Ptr, *mut f32);

    /// The volume the title gave its mastering voice (f32 bits), for the ASIO tap.
    static TITLE_VOLUME: AtomicUsize = AtomicUsize::new(0x3F80_0000);

    fn follow_voice(voice: Ptr) {
        let config = config();
        if config.volume.is_none() && !config.asio {
            return;
        }
        track(voice);
        // SAFETY: an IXAudio2MasteringVoice (no IUnknown: the voice methods from slot 0).
        unsafe {
            hook(
                voice,
                VOICE_SET_VOLUME,
                voice_set_volume as *const () as usize,
            );
            hook(
                voice,
                VOICE_GET_VOLUME,
                voice_get_volume as *const () as usize,
            );
            if let Some(k) = config.volume {
                original::<SetVolume>(voice, VOICE_SET_VOLUME)(voice, k, 0);
            }
        }
    }

    /// The title's volume times ours.
    extern "system" fn voice_set_volume(this: Ptr, volume: f32, operation: u32) -> HRESULT {
        let k = if tracked(this) {
            TITLE_VOLUME.store(volume.to_bits() as usize, Ordering::Relaxed);
            config().volume.unwrap_or(1.0)
        } else {
            1.0
        };
        (unsafe { original::<SetVolume>(this, VOICE_SET_VOLUME) })(this, volume * k, operation)
    }

    /// What the tap multiplies by: the mastering voice's volume comes after
    /// its effects, so the interface would otherwise get the mix without it.
    fn tap_volume() -> f32 {
        f32::from_bits(TITLE_VOLUME.load(Ordering::Relaxed) as u32) * config().volume.unwrap_or(1.0)
    }

    /// Our XAPO: an in-place effect that hands each block of the mastering
    /// voice's mix to the ASIO interface and clears it.
    mod tap {
        use std::sync::atomic::{AtomicU32, Ordering};

        use super::{Guid, HRESULT, Ptr, S_OK};
        use crate::audio_out::{Format, Samples};

        const IID_UNKNOWN: Guid = Guid(0, 0, 0, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);
        const IID_XAPO: Guid = Guid(
            0xA410B984,
            0x9839,
            0x4819,
            [0xA0, 0xBE, 0x28, 0x56, 0xAE, 0x6B, 0x3A, 0xDB],
        );
        const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
        const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
        const FORMAT_UNSUPPORTED: HRESULT = 0x8897_0001_u32 as i32;
        /// XAPO_BUFFER_VALID.
        const VALID: u32 = 1;

        #[repr(C)]
        struct Tap {
            table: &'static Table,
            refs: AtomicU32,
            channels: AtomicU32,
            rate: AtomicU32,
        }

        #[repr(C)]
        struct LockParams {
            format: *const u8,
            max_frames: u32,
        }

        #[repr(C)]
        struct ProcessParams {
            buffer: *mut u8,
            flags: u32,
            frames: u32,
        }

        #[repr(C)]
        struct Table([*const (); 13]);
        // SAFETY: function addresses only.
        unsafe impl Sync for Table {}

        static TABLE: Table = Table([
            query_interface as *const (),
            add_ref as *const (),
            release as *const (),
            registration as *const (),
            input_supported as *const (),
            output_supported as *const (),
            initialize as *const (),
            reset as *const (),
            lock_for_process as *const (),
            unlock_for_process as *const (),
            process as *const (),
            calc_frames as *const (),
            calc_frames as *const (),
        ]);

        /// The one tap (never freed; XAudio2 holds references to it).
        pub(super) fn object() -> Ptr {
            static TAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *TAP.get_or_init(|| {
                Box::into_raw(Box::new(Tap {
                    table: &TABLE,
                    refs: AtomicU32::new(1),
                    channels: AtomicU32::new(0),
                    rate: AtomicU32::new(0),
                })) as usize
            }) as Ptr
        }

        fn me(this: Ptr) -> &'static Tap {
            // SAFETY: XAudio2 calls these on our object only.
            unsafe { &*(this as *const Tap) }
        }

        extern "system" fn query_interface(this: Ptr, iid: *const Guid, out: *mut Ptr) -> HRESULT {
            if out.is_null() {
                return E_NOINTERFACE;
            }
            // SAFETY: XAudio2's interface id and out pointer.
            unsafe {
                if !iid.is_null() && (*iid == IID_XAPO || *iid == IID_UNKNOWN) {
                    me(this).refs.fetch_add(1, Ordering::Relaxed);
                    *out = this;
                    return S_OK;
                }
                *out = std::ptr::null_mut();
            }
            E_NOINTERFACE
        }

        extern "system" fn add_ref(this: Ptr) -> u32 {
            me(this).refs.fetch_add(1, Ordering::Relaxed) + 1
        }

        extern "system" fn release(this: Ptr) -> u32 {
            // Kept for good at one or more: a static object.
            let keep = |r: u32| r.saturating_sub(1).max(1);
            let before = me(this)
                .refs
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |r| Some(keep(r)))
                .unwrap_or(1);
            keep(before)
        }

        /// XAPO_REGISTRATION_PROPERTIES: in place, same format in and out, one buffer each way.
        extern "system" fn registration(_: Ptr, out: *mut *mut u8) -> HRESULT {
            type Alloc = extern "system" fn(usize) -> *mut u8;
            const SIZE: usize = 16 + 512 + 512 + 4 * 7;
            let Some(alloc) = crate::host::function("ole32.dll", "CoTaskMemAlloc") else {
                return E_OUTOFMEMORY;
            };
            // SAFETY: CoTaskMemAlloc's signature.
            let alloc: Alloc = unsafe { std::mem::transmute(alloc) };
            let p = alloc(SIZE);
            if p.is_null() || out.is_null() {
                return E_OUTOFMEMORY;
            }
            // SAFETY: SIZE bytes of ours; XAudio2 frees them with CoTaskMemFree.
            unsafe {
                std::ptr::write_bytes(p, 0, SIZE);
                let name: Vec<u16> = "victory ASIO tap".encode_utf16().collect();
                std::ptr::copy_nonoverlapping(name.as_ptr(), p.add(16).cast::<u16>(), name.len());
                let words = p.add(16 + 1024).cast::<u32>();
                // Major, minor, flags (channels, rate, bits and buffer count match; in place), buffer counts.
                for (i, v) in [1_u32, 0, 0x3F, 1, 1, 1, 1].into_iter().enumerate() {
                    words.add(i).write_unaligned(v);
                }
                *out = p;
            }
            S_OK
        }

        fn float(format: *const u8) -> Option<Format> {
            if format.is_null() {
                return None;
            }
            // SAFETY: a WAVEFORMATEX with cbSize bytes after it.
            let f = unsafe {
                let extra = usize::from(u16::from_le_bytes([*format.add(16), *format.add(17)]));
                crate::audio_out::parse_format(std::slice::from_raw_parts(
                    format,
                    18 + extra.min(22),
                ))?
            };
            (f.samples == Samples::F32).then_some(f)
        }

        extern "system" fn input_supported(
            _: Ptr,
            _: *const u8,
            requested: *const u8,
            supported: *mut *mut u8,
        ) -> HRESULT {
            if !supported.is_null() {
                // SAFETY: XAudio2's out pointer.
                unsafe { *supported = std::ptr::null_mut() };
            }
            if float(requested).is_some() {
                S_OK
            } else {
                FORMAT_UNSUPPORTED
            }
        }

        extern "system" fn output_supported(
            this: Ptr,
            input: *const u8,
            requested: *const u8,
            supported: *mut *mut u8,
        ) -> HRESULT {
            input_supported(this, input, requested, supported)
        }

        extern "system" fn initialize(_: Ptr, _: *const u8, _: u32) -> HRESULT {
            S_OK
        }

        extern "system" fn reset(_: Ptr) {}

        extern "system" fn lock_for_process(
            this: Ptr,
            inputs: u32,
            input: *const LockParams,
            _: u32,
            _: *const LockParams,
        ) -> HRESULT {
            // SAFETY: XAudio2's parameters, one input.
            let format = (inputs >= 1 && !input.is_null())
                .then(|| float(unsafe { (*input).format }))
                .flatten();
            let Some(f) = format else {
                return FORMAT_UNSUPPORTED;
            };
            me(this)
                .channels
                .store(u32::from(f.channels), Ordering::Relaxed);
            me(this).rate.store(f.rate, Ordering::Relaxed);
            S_OK
        }

        extern "system" fn unlock_for_process(_: Ptr) {}

        extern "system" fn process(
            this: Ptr,
            inputs: u32,
            input: *const ProcessParams,
            outputs: u32,
            output: *mut ProcessParams,
            enabled: i32,
        ) {
            if inputs < 1 || input.is_null() {
                return;
            }
            // SAFETY: XAudio2's parameters: one buffer, in place.
            let (buffer, flags, frames) =
                unsafe { ((*input).buffer, (*input).flags, (*input).frames) };
            let mut out_flags = flags;
            let tap = me(this);
            let channels = tap.channels.load(Ordering::Relaxed) as u16;
            if enabled != 0
                && flags == VALID
                && frames > 0
                && !buffer.is_null()
                && channels > 0
                && super::super::config().asio
                && super::super::claim(this as usize, super::super::RANK_XAUDIO2)
            {
                let format = Format {
                    samples: Samples::F32,
                    channels,
                    rate: tap.rate.load(Ordering::Relaxed),
                    block: channels * 4,
                };
                // SAFETY: the block XAudio2 hands us, `frames` frames of float.
                if unsafe { super::super::to_asio(&format, buffer, frames, super::tap_volume()) } {
                    // SAFETY: as above, ours to change in place.
                    unsafe {
                        std::ptr::write_bytes(
                            buffer,
                            0,
                            frames as usize * usize::from(channels) * 4,
                        )
                    };
                    out_flags = 0; // XAPO_BUFFER_SILENT
                }
            }
            if outputs >= 1 && !output.is_null() {
                // SAFETY: XAudio2's output parameters.
                unsafe {
                    (*output).flags = out_flags;
                    (*output).frames = frames;
                }
            }
        }

        extern "system" fn calc_frames(_: Ptr, frames: u32) -> u32 {
            frames
        }

        #[cfg(test)]
        mod tests {
            use super::*;

            #[test]
            fn the_tap_is_an_xapo() {
                let tap = object();
                let mut out = std::ptr::null_mut();
                assert_eq!(query_interface(tap, &IID_XAPO, &mut out), S_OK);
                assert_eq!(out, tap);
                let other = Guid(1, 2, 3, [4; 8]);
                assert_eq!(query_interface(tap, &other, &mut out), E_NOINTERFACE);
                assert!(out.is_null());
                for _ in 0..4 {
                    assert!(release(tap) >= 1, "never freed");
                }
                assert_eq!(calc_frames(tap, 480), 480);
                let mut props = std::ptr::null_mut();
                assert_eq!(registration(tap, &mut props), S_OK);
                // Flags at 16 + 1024 + 8.
                assert_eq!(
                    unsafe { props.add(16 + 1024 + 8).cast::<u32>().read_unaligned() },
                    0x3F
                );
                // Float in, anything else refused.
                let mut f = vec![3_u8, 0, 2, 0];
                f.extend(48000_u32.to_le_bytes());
                f.extend((48000_u32 * 8).to_le_bytes());
                f.extend([8, 0, 32, 0, 0, 0]);
                assert_eq!(
                    input_supported(tap, f.as_ptr(), f.as_ptr(), std::ptr::null_mut()),
                    S_OK
                );
                f[0] = 1;
                f[14] = 16;
                assert_eq!(
                    input_supported(tap, f.as_ptr(), f.as_ptr(), std::ptr::null_mut()),
                    FORMAT_UNSUPPORTED
                );
            }

            #[test]
            fn without_an_interface_the_mix_passes_untouched() {
                let tap = object();
                let mut f = vec![3_u8, 0, 2, 0];
                f.extend(48000_u32.to_le_bytes());
                f.extend((48000_u32 * 8).to_le_bytes());
                f.extend([8, 0, 32, 0, 0, 0]);
                let lock = LockParams {
                    format: f.as_ptr(),
                    max_frames: 480,
                };
                assert_eq!(lock_for_process(tap, 1, &lock, 1, &lock), S_OK);
                let mut samples = [0.5_f32; 8];
                let input = ProcessParams {
                    buffer: samples.as_mut_ptr().cast(),
                    flags: VALID,
                    frames: 4,
                };
                let mut output = ProcessParams {
                    buffer: samples.as_mut_ptr().cast(),
                    flags: 0,
                    frames: 0,
                };
                process(tap, 1, &input, 1, &mut output, 1);
                // No host DLL in tests: nothing takes the mix, so it is left for the device.
                assert_eq!((output.flags, output.frames), (VALID, 4));
                assert_eq!(samples, [0.5; 8]);
            }
        }
    }

    /// What the title set, without ours.
    extern "system" fn voice_get_volume(this: Ptr, out: *mut f32) {
        (unsafe { original::<GetVolume>(this, VOICE_GET_VOLUME) })(this, out);
        let k = if tracked(this) {
            config().volume.unwrap_or(1.0)
        } else {
            1.0
        };
        if k > 0.0 && !out.is_null() {
            unsafe { *out /= k };
        }
    }

    #[cfg(test)]
    pub(super) fn render_release_for_test(render: Ptr, data: *mut u8, frames: u32) -> HRESULT {
        let mut p = std::ptr::null_mut();
        assert_eq!(render_get_buffer(render, frames, &mut p), S_OK);
        // SAFETY: the test's buffer.
        unsafe { std::ptr::copy_nonoverlapping(data, p, frames as usize * 8) };
        render_release_buffer(render, frames, 0)
    }
}

/// Whether the samples of the title's streams are changed (the volume) or copied out (ASIO).
fn samples_wanted() -> bool {
    config().volume.is_some() || config().asio
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_percentages() {
        assert_eq!(volume_from(None), None);
        assert_eq!(volume_from(Some("")), None);
        assert_eq!(
            volume_from(Some("100")),
            None,
            "full volume changes nothing"
        );
        assert_eq!(volume_from(Some("50")), Some(0.5));
        assert_eq!(volume_from(Some(" 0 ")), Some(0.0));
        assert_eq!(volume_from(Some("12.5")), Some(0.125));
        for bad in ["-1", "101", "loud", "NaN"] {
            assert_eq!(volume_from(Some(bad)), None, "{bad}");
        }
    }

    fn waveformat(
        tag: u16,
        channels: u16,
        rate: u32,
        bits: u16,
        extensible_kind: Option<u32>,
    ) -> Vec<u8> {
        let block = channels * bits / 8;
        let mut v = Vec::new();
        v.extend(tag.to_le_bytes());
        v.extend(channels.to_le_bytes());
        v.extend(rate.to_le_bytes());
        v.extend((rate * u32::from(block)).to_le_bytes());
        v.extend(block.to_le_bytes());
        v.extend(bits.to_le_bytes());
        match extensible_kind {
            Some(kind) => {
                v.extend(22_u16.to_le_bytes());
                v.extend(bits.to_le_bytes());
                v.extend(3_u32.to_le_bytes());
                v.extend(kind.to_le_bytes());
                v.extend([
                    0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
                ]);
            }
            None => v.extend(0_u16.to_le_bytes()),
        }
        v
    }

    #[test]
    fn formats() {
        let f = parse_format(&waveformat(0xFFFE, 2, 48000, 32, Some(3))).unwrap();
        assert_eq!(
            f,
            Format {
                samples: Samples::F32,
                channels: 2,
                rate: 48000,
                block: 8
            }
        );
        assert_eq!(
            parse_format(&waveformat(1, 2, 44100, 16, None))
                .unwrap()
                .samples,
            Samples::I16
        );
        assert_eq!(
            parse_format(&waveformat(0xFFFE, 6, 48000, 32, Some(1)))
                .unwrap()
                .samples,
            Samples::I32
        );
        assert_eq!(
            parse_format(&waveformat(3, 2, 48000, 32, None))
                .unwrap()
                .samples,
            Samples::F32
        );
        assert_eq!(
            parse_format(&waveformat(1, 2, 48000, 24, None))
                .unwrap()
                .samples,
            Samples::Other
        );
        assert_eq!(parse_format(&[1, 0, 2]), None, "too short");
    }

    #[test]
    fn scaling_samples() {
        let f = |samples, channels| Format {
            samples,
            channels,
            rate: 48000,
            block: 4,
        };
        let mut a = [1.0_f32, -0.5, 0.25, 1.0];
        unsafe { scale(&f(Samples::F32, 2), a.as_mut_ptr().cast(), 2, 0.5) };
        assert_eq!(a, [0.5, -0.25, 0.125, 0.5]);
        let mut b = [i16::MAX, i16::MIN, 100];
        unsafe { scale(&f(Samples::I16, 1), b.as_mut_ptr().cast(), 2, 0.5) };
        assert_eq!(b, [16383, -16384, 100], "only the frames asked");
        let mut c = [i32::MAX, -1000];
        unsafe { scale(&f(Samples::I32, 2), c.as_mut_ptr().cast(), 1, 0.0) };
        assert_eq!(c, [0, 0]);
        let mut d = [7_u8; 6];
        unsafe { scale(&f(Samples::Other, 2), d.as_mut_ptr(), 1, 0.0) };
        assert_eq!(d, [7; 6]);
    }

    #[test]
    fn samples_for_the_interface() {
        let stereo = Format {
            samples: Samples::F32,
            channels: 2,
            rate: 48000,
            block: 8,
        };
        let data = [0.5_f32, -1.0, 2.0, 0.0];
        let mut got = Vec::new();
        let taken = unsafe {
            to_s16(&stereo, data.as_ptr().cast(), 2, 1.0, |pcm, n, ch| {
                got.extend_from_slice(pcm);
                assert_eq!((n, ch), (2, 2));
                n as i32
            })
        };
        assert_eq!(taken, 2);
        assert_eq!(got, [16383, -32767, 32767, 0], "clipped at full scale");
        // Six channels: the first two; 16-bit in; half volume.
        let six = Format {
            samples: Samples::I16,
            channels: 6,
            rate: 48000,
            block: 12,
        };
        let data: Vec<i16> = (0..12).map(|i| i * 1000).collect();
        let mut got = Vec::new();
        unsafe {
            to_s16(&six, data.as_ptr().cast(), 2, 0.5, |pcm, n, _| {
                got.extend_from_slice(pcm);
                n as i32
            })
        };
        assert_eq!(got, [0, 499, 2999, 3499]);
        // A long buffer goes in chunks; a writer that takes nothing stops it.
        let mono = Format {
            samples: Samples::F32,
            channels: 1,
            rate: 44100,
            block: 4,
        };
        let data = vec![0.25_f32; 1300];
        let mut calls = 0;
        let taken = unsafe {
            to_s16(&mono, data.as_ptr().cast(), 1300, 1.0, |_, n, ch| {
                calls += 1;
                assert_eq!(ch, 1);
                n as i32
            })
        };
        assert_eq!((taken, calls), (1300, 3));
        let taken = unsafe { to_s16(&mono, data.as_ptr().cast(), 1300, 1.0, |_, _, _| 0) };
        assert_eq!(taken, 0);
    }

    #[test]
    fn one_stream_has_the_interface() {
        assert!(claim(0x1000, RANK_XAUDIO2));
        assert!(claim(0x1000, RANK_XAUDIO2), "again: still the same one");
        assert!(
            !claim(0x2000, RANK_XAUDIO2),
            "another stream keeps its device"
        );
        assert!(
            claim(0x3000, RANK_WASAPI),
            "a WASAPI stream takes it over from XAudio2's mix"
        );
        assert!(
            !claim(0x1000, RANK_XAUDIO2),
            "which goes back to its device"
        );
        assert!(
            !claim(0x4000, RANK_WASAPI),
            "the first WASAPI stream keeps it"
        );
    }

    /// A stand-in IAudioRenderClient: a table with GetBuffer and ReleaseBuffer of ours.
    #[cfg(windows)]
    mod fake {
        use std::ffi::c_void;
        use std::sync::Mutex;

        pub static BUFFER: Mutex<[f32; 4]> = Mutex::new([0.0; 4]);
        pub static RELEASED: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());

        extern "system" fn get_buffer(_: *mut c_void, _: u32, data: *mut *mut u8) -> i32 {
            unsafe { *data = BUFFER.lock().unwrap().as_mut_ptr().cast() };
            0
        }
        extern "system" fn release_buffer(_: *mut c_void, frames: u32, flags: u32) -> i32 {
            RELEASED.lock().unwrap().push((frames, flags));
            0
        }
        extern "system" fn nothing() {}

        #[repr(C)]
        pub struct Object(pub *const usize);

        pub fn object() -> Object {
            let table: &'static mut [usize; 5] = Box::leak(Box::new([
                nothing as *const () as usize,
                nothing as *const () as usize,
                nothing as *const () as usize,
                get_buffer as *const () as usize,
                release_buffer as *const () as usize,
            ]));
            Object(table.as_ptr())
        }
    }

    #[cfg(windows)]
    #[test]
    fn hooked_render_client_passes_through_to_its_original() {
        // The config is read once per process; with no VICTORY_VOLUME it asks for nothing, so the
        // hook passes every sample as it is and the original still runs.
        let mut object = fake::object();
        let render = (&mut object as *mut fake::Object).cast();
        let format = Format {
            samples: Samples::F32,
            channels: 2,
            rate: 48000,
            block: 8,
        };
        hooks::follow_render(render, format);
        let table = object.0;
        assert_ne!(unsafe { *table.add(4) }, 0);
        let mut data = [0.5_f32, -0.5, 1.0, 0.0];
        assert_eq!(
            hooks::render_release_for_test(render, data.as_mut_ptr().cast(), 2),
            0
        );
        assert_eq!(*fake::RELEASED.lock().unwrap(), [(2, 0)]);
        let expect = config().volume.unwrap_or(1.0);
        assert_eq!(fake::BUFFER.lock().unwrap()[0], 0.5 * expect);
        // A second follow of the same table patches nothing twice.
        hooks::follow_render(render, format);
        assert_eq!(
            hooks::render_release_for_test(render, data.as_mut_ptr().cast(), 1),
            0
        );
        assert_eq!(fake::RELEASED.lock().unwrap().len(), 2);
    }
}
